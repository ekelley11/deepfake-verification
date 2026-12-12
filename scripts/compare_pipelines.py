"""Compare whole login pipelines on the same held-out app recordings.

Usage (from the repo root; a few minutes on a laptop):
    .venv\\Scripts\\python scripts/compare_pipelines.py
    .venv\\Scripts\\python scripts/compare_pipelines.py --split speaker     test speaker never heard in training

Configurations (all include the phrase and speaker checks):
    Experiment 1   original AASIST
    Experiment 2   multi-window AASIST
    Experiment 3   original AASIST + LFCC-GMM replay detector
    Experiment 4   multi-window AASIST + LFCC-GMM replay detector
    Experiment 5   wav2vec 2.0 + LFCC-GMM replay detector (the app since Dec 12)

Fairness: nested cross-validation. The recordings are split into folds. For each fold, the
replay GMMs are trained and the AASIST and replay thresholds are chosen using only the other folds, then the
fold is judged once. The wav2vec 2.0 threshold is the model's own (0), never chosen here. Every recording is therefore tested by a system that never saw it. The
phrase and speaker thresholds are fixed in pipeline/config.py; the speaker threshold was
chosen earlier on some of these recordings, so impostor results are slightly optimistic.
"""
import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import config, datasets, detect, liveness, metrics, replay, verify  # noqa: E402
from pipeline.audio import load_untrimmed  # noqa: E402
from pipeline.enroll import load_voiceprint  # noqa: E402
from pipeline.features import LfccConfig  # noqa: E402
from preprocessing.preprocess import preprocess  # noqa: E402

MAX_FRR = 0.05  # AASIST rates clones above live people, so no threshold separates them: let 95% of live people pass
SPOOF_METHODS = ("original", "multi_window", "wav2vec2")
EXPERIMENTS = {
    "1": ("Original AASIST", ["original"]),
    "2": ("Multi-window AASIST", ["multi_window"]),
    "3": ("Original AASIST + replay", ["original", "replay"]),
    "4": ("Multi-window AASIST + replay", ["multi_window", "replay"]),
    "5": ("wav2vec 2.0 + replay", ["wav2vec2", "replay"]),
}
DETECTOR_NAMES = {"original": "AASIST, original", "multi_window": "AASIST, multi-window", "wav2vec2": "wav2vec 2.0",
                  "replay": "LFCC-GMM replay"}
CATEGORY_NAMES = {"genuine": "Genuine", "impostor": "Impostor", "ai_clone": "AI clone", "replay": "Replay",
                  "replay_ai": "Replayed AI clone"}
COLORS = {"original": "#257de0", "multi_window": "#f47230", "wav2vec2": "#2a7a52", "replay": "#6a4ce2"}
CAT_COLORS = {"genuine": "#2a7a52", "impostor": "#257de0", "replay": "#f47230", "ai_clone": "#6a4ce2",
              "replay_ai": "#6a4ce2"}
INK, INK_2, GRID, AXIS, MARK = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b8860b"


# ---------------------------------------------------------------- scoring
def measure(recordings, aggregation):
    """Everything that doesn't depend on the split: raw scores, features and timings."""
    [detect.warm_up(m) for m in SPOOF_METHODS], verify.warm_up(), liveness.warm_up()
    n = len(recordings)
    s = {k: np.full(n, np.nan) for k in ("phrase", "speaker", *SPOOF_METHODS)}
    t = {k: np.full(n, np.nan) for k in ("phrase", "speaker", *SPOOF_METHODS, "replay")}
    frames, learn, lfcc_cfg, gmm_cfg = [], [], LfccConfig(), replay.GmmConfig()
    for i, r in enumerate(datasets.progress(recordings, "Scoring")):
        def timed(key, fn):
            started = time.perf_counter()
            out = fn()
            t[key][i] = time.perf_counter() - started
            return out
        s["phrase"][i] = liveness.match(r.phrase, timed("phrase", lambda: liveness.transcribe(r.path)))
        s["speaker"][i] = timed("speaker", lambda: verify.similarity(
            verify.embed(preprocess(r.path)), load_voiceprint(r.claimed)))
        for m in SPOOF_METHODS:
            s[m][i] = timed(m, lambda: detect.analyze(r.path, m, aggregation)).score
        frames.append(timed("replay", lambda: replay.features(load_untrimmed(r.path), lfcc_cfg, gmm_cfg.speech_only)))
        learn.append(replay.training_features(load_untrimmed(r.path), lfcc_cfg, gmm_cfg))
    return s, t, (frames, learn), lfcc_cfg, gmm_cfg


def judge(recordings, scores, times, frames, split, lfcc_cfg, gmm_cfg):
    """Held-out replay scores, and per-recording thresholds chosen without that recording."""
    frames, learn = frames
    live = np.array([r.is_live for r in recordings])
    replayed = np.array([r.label in datasets.REPLAYED for r in recordings])
    fit_ok = live | replayed  # file-upload clones never went through a loudspeaker
    ai = np.array([r.label in datasets.AI for r in recordings])
    scores["replay"] = np.full(len(recordings), np.nan)
    thresholds = {k: np.full(len(recordings), np.nan) for k in (*SPOOF_METHODS, "replay")}
    thresholds["wav2vec2"][:] = config.SPOOF_THRESHOLDS["wav2vec2"]
    for test in datasets.progress(split, "Cross-validation folds"):
        rest = np.setdiff1d(np.arange(len(recordings)), test)
        fit = rest[fit_ok[rest]]
        for m in ("original", "multi_window"):
            thresholds[m][test] = metrics.pick_threshold(
                scores[m][rest[live[rest]]], scores[m][rest[ai[rest]]], "max_frr", MAX_FRR)
        # Inner cross-validation: scores for choosing the threshold come from models that
        # didn't train on them either.
        sub = [recordings[i] for i in fit]
        n_inner = min(5, int((~live[fit]).sum()))
        if n_inner < 2:
            raise ValueError("Not enough replayed recordings outside this fold. Record more, or use --split source.")
        inner = replay.cross_val_scores([frames[i] for i in fit], live[fit],
                                        datasets.folds(sub, "source", n_inner), lfcc_cfg, gmm_cfg,
                                        [learn[i] for i in fit])
        thresholds["replay"][test] = metrics.pick_threshold(inner[live[fit]], inner[~live[fit]])
        model = replay.train({"live": [learn[i] for i in fit if live[i]],
                              "replay": [learn[i] for i in fit if not live[i]]}, lfcc_cfg, gmm_cfg)
        for i in test:
            started = time.perf_counter()
            scores["replay"][i] = model.score_features(frames[i])
            times["replay"][i] += time.perf_counter() - started
    return thresholds


# ---------------------------------------------------------------- charts
def style(ax, grid="x"):
    ax.grid(axis=grid, color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=10, length=0)


def title(ax, text):
    ax.set_title(text, loc="left", color=INK, fontsize=12, fontweight="bold", pad=10)


def save(fig, out, name):
    fig.savefig(out / name, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_distributions(out, recordings, scores, thresholds):
    labels = np.array([r.label for r in recordings])
    cats = [c for c in datasets.LABELS if (labels == c).any()]
    fig, axes = plt.subplots(len(DETECTOR_NAMES), 1, figsize=(10, 3.2 * len(DETECTOR_NAMES)))
    rng = np.random.default_rng(0)
    for ax, d in zip(axes, DETECTOR_NAMES):
        lo, hi = np.nanmin(thresholds[d]), np.nanmax(thresholds[d])
        ax.axvspan(lo, max(hi, lo + 0.02), color=MARK, alpha=0.35, zorder=1)
        ax.text(hi, len(cats) - 0.42, f"  threshold {np.nanmedian(thresholds[d]):+.1f}", color=INK, fontsize=10, va="bottom")
        for i, c in enumerate(cats):
            v = scores[d][labels == c]
            ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=60, color=CAT_COLORS[c], edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_yticks(range(len(cats)), [f"{CATEGORY_NAMES[c]}  (n={(labels == c).sum()})" for c in cats])
        ax.set_ylim(len(cats) - 0.35, -0.6)
        style(ax)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", labelcolor=INK, labelsize=11)
        title(ax, DETECTOR_NAMES[d])
        ax.set_xlabel("Held-out score (higher = more genuine; passes at or right of the line)", color=INK_2, fontsize=10)
    fig.tight_layout(h_pad=2.5)
    save(fig, out, "score_distributions.png")


def plot_roc(out, live_scores, attack_scores, attack_name, file):
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
    ax.text(0.62, 0.57, "guessing", color=INK_2, fontsize=10, rotation=43)
    for d, name in DETECTOR_NAMES.items():
        _, fars, frrs = metrics.curve(live_scores[d], attack_scores[d])
        ax.plot(frrs, 1 - fars, color=COLORS[d], linewidth=2.5, drawstyle="steps-post", zorder=3,
                label=f"{name}  (AUC {metrics.roc_auc(live_scores[d], attack_scores[d]):.2f})")
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax.set_xlabel("Live people refused (false rejection rate)", color=INK_2)
    ax.set_ylabel(f"{attack_name} caught", color=INK_2)
    style(ax, "both")
    title(ax, f"ROC: live people vs. {attack_name.lower()}")
    ax.legend(loc="lower right", frameon=False, fontsize=10, labelcolor=INK)
    save(fig, out, file)


def plot_error_curves(out, live_scores, attack_scores, thresholds, attack_name):
    fig, axes = plt.subplots(1, len(DETECTOR_NAMES), figsize=(4.3 * len(DETECTOR_NAMES), 4.2), sharey=True)
    for ax, (d, name) in zip(axes, DETECTOR_NAMES.items()):
        pooled = np.concatenate([live_scores[d], attack_scores[d]])
        t = np.linspace(pooled.min() - 0.5, pooled.max() + 0.5, 1500)
        fars = np.array([metrics.far(attack_scores[d], x) for x in t])
        frrs = np.array([metrics.frr(live_scores[d], x) for x in t])
        ax.plot(t, 100 * fars, color="#f47230", linewidth=2.5, label=f"{attack_name} let in (FAR)")
        ax.plot(t, 100 * frrs, color="#2a7a52", linewidth=2.5, linestyle=(0, (5, 2)), label="Live people refused (FRR)")
        ax.axvline(np.nanmedian(thresholds[d]), color=MARK, linewidth=2, linestyle=(0, (1.5, 2)), label="Threshold")
        title(ax, f"{name}  (EER {metrics.eer(live_scores[d], attack_scores[d])[0]:.0%})")
        ax.set_xlabel("Threshold", color=INK_2)
        style(ax, "y")
    axes[0].set_ylabel("Error rate (%)", color=INK_2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=10, labelcolor=INK, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    save(fig, out, "far_frr_curves.png")


def plot_confusion(out, results):
    fig, axes = plt.subplots(1, len(EXPERIMENTS), figsize=(3.3 * len(EXPERIMENTS), 3.7))
    for ax, e in zip(axes, EXPERIMENTS):
        m = results[e]["overall"]
        grid = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=float)
        share = grid / np.maximum(1, grid.sum(axis=1, keepdims=True))
        ax.imshow(share, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#f4f8f5", "#2a7a52"]), vmin=0, vmax=1)
        for y in range(2):
            for x in range(2):
                ax.text(x, y, f"{int(grid[y, x])}", ha="center", va="center", fontsize=20, color="white" if share[y, x] > 0.55 else INK)
        ax.set_xticks([0, 1], ["Let in", "Refused"])
        ax.set_yticks([0, 1], ["Should\npass", "Should\nfail"] if e == "1" else ["", ""])
        ax.tick_params(length=0, labelsize=10, labelcolor=INK)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"Experiment {e}\n{EXPERIMENTS[e][0]}", loc="left", fontsize=10.5, color=INK, fontweight="bold")
    fig.tight_layout()
    save(fig, out, "confusion_matrices.png")


def plot_comparison(out, results, cats):
    fig, axes = plt.subplots(1, len(cats), figsize=(3.9 * len(cats) + 2, 3.6), sharey=True)
    names = [f"{e}. {EXPERIMENTS[e][0]}" for e in EXPERIMENTS]
    for ax, c in zip(np.atleast_1d(axes), cats):
        for i, e in enumerate(EXPERIMENTS):
            k, n = results[e]["accepted"][c]
            lo, hi = metrics.wilson(k, n)
            ax.barh(i, 100 * k / n, height=0.55, color=CAT_COLORS[c], zorder=2)
            ax.plot([100 * lo, 100 * hi], [i, i], color=INK, linewidth=1.5, zorder=3)
            ax.text(100 * hi + 2.5, i, f"{k} of {n}", va="center", fontsize=10, color=INK)
        ax.set_yticks(range(len(names)), names)
        ax.set_ylim(len(names) - 0.4, -0.6)
        ax.set_xlim(0, 125)
        ax.set_xticks([0, 50, 100])
        ax.set_xlabel("% let in, with 95% interval", color=INK_2, fontsize=10)
        style(ax)
        ax.tick_params(axis="y", labelcolor=INK, labelsize=11)
        title(ax, f"{CATEGORY_NAMES[c]}: " + ("higher is better" if c == "genuine" else "lower is better"))
    fig.tight_layout(w_pad=2)
    save(fig, out, "performance_comparison.png")


def plot_runtime(out, times):
    parts = [("phrase", "Phrase (Whisper)", "#2a7a52"), ("speaker", "Speaker (ECAPA)", "#257de0"),
             ("deepfake", "Deepfake", "#f47230"), ("replay", "Replay (LFCC-GMM)", "#6a4ce2")]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i, e in enumerate(EXPERIMENTS):
        used, left = EXPERIMENTS[e][1], 0.0
        for key, name, color in parts:
            if key == "replay" and "replay" not in used:
                continue
            v = times[used[0] if key == "deepfake" else key].mean()
            ax.barh(i, v, left=left, height=0.55, color=color, edgecolor="white", linewidth=2, label=name if e == "3" else None)
            left += v
        ax.text(left + 0.02, i, f"{left:.2f} s", va="center", fontsize=10.5, color=INK)
    ax.set_yticks(range(len(EXPERIMENTS)), [f"{e}. {EXPERIMENTS[e][0]}" for e in EXPERIMENTS])
    ax.set_ylim(len(EXPERIMENTS) - 0.4, -0.6)
    ax.margins(x=0.1)
    style(ax)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=11)
    ax.set_xlabel("Average seconds per login on this laptop's CPU", color=INK_2)
    title(ax, "Time per login")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=10, labelcolor=INK, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, out, "runtime.png")


# ---------------------------------------------------------------- report
def pct(x):
    return "n/a" if x is None or np.isnan(x) else f"{100 * x:.1f}%"


def ci(pair):
    return f"{100 * pair[0]:.0f}–{100 * pair[1]:.0f}%"


def report(recordings, scores, thresholds, times, results, cats, split_name, args) -> str:
    labels = np.array([r.label for r in recordings])
    live = np.array([r.is_live for r in recordings])
    missing = [CATEGORY_NAMES[c] for c in datasets.LABELS if c not in cats]
    out = [
        "# Pipeline comparison", "",
        f"Generated by `scripts/compare_pipelines.py` on {datetime.now():%Y-%m-%d %H:%M}. "
        f"{len(recordings)} app recordings: " + ", ".join(f"{(labels == c).sum()} {CATEGORY_NAMES[c].lower()}" for c in cats) + ".", "",
        f"Held-out test: {split_name}. The replay model and the AASIST and replay thresholds never see the recording "
        "being judged. The wav2vec 2.0 threshold is the model's own (0), not chosen from any recording. A login is let in only if every check in the configuration passes.", "",
        f"The phrase ({config.LIVENESS_THRESHOLD}) and speaker ({config.VERIFY_THRESHOLD}) thresholds are fixed, and they were "
        "chosen using some of these same recordings, so the impostor column is probably a little optimistic.", "",
    ]
    if missing:
        out += [f"**Not tested: {', '.join(missing)}.** There are no recordings of these, so nothing here says how well "
                "any configuration catches AI-generated voices.", ""]
    out += ["## Logins let in", "", "95% Wilson confidence intervals in brackets.", "",
            "| Configuration | " + " | ".join(CATEGORY_NAMES[c] + (" (want 100%)" if c == "genuine" else " (want 0%)") for c in cats) + " |",
            "|---|" + "---|" * len(cats)]
    for e, (name, _) in EXPERIMENTS.items():
        cells = []
        for c in cats:
            k, n = results[e]["accepted"][c]
            cells.append(f"{k} of {n} ({ci(metrics.wilson(k, n))})")
        out.append(f"| {e}. {name} | " + " | ".join(cells) + " |")
    out += ["", "## Overall decision metrics", "",
            "Positive class = an attempt that should be refused (impostor or attack). FAR = those let in. FRR = genuine users refused.", "",
            "| Configuration | Accuracy | Balanced accuracy | Precision | Recall | F1 | FAR | FRR | Time per login |",
            "|---|---|---|---|---|---|---|---|---|"]
    for e, (name, used) in EXPERIMENTS.items():
        m, t = results[e]["overall"], results[e]["time"]
        out.append(f"| {e}. {name} | " + " | ".join(pct(m[k]) for k in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "far", "frr"))
                   + f" | {t.mean():.2f} ± {t.std():.2f} s |")
    out += ["", "## Each detector on its own", "",
            "Live people (genuine and impostor) against each attack type. Higher score = more genuine.", "",
            "| Detector | Attack | Threshold (median) | Attacks let in (FAR) | Live people refused (FRR) | EER | AUC | Inference time |",
            "|---|---|---|---|---|---|---|---|"]
    for d, name in DETECTOR_NAMES.items():
        for c in [c for c in cats if c not in datasets.LIVE]:
            g, a = scores[d][live], scores[d][labels == c]
            gp, ap = g >= thresholds[d][live], a >= thresholds[d][labels == c]
            m = metrics.decision_metrics(gp, ap)
            out.append(f"| {name} | {CATEGORY_NAMES[c]} | {np.median(thresholds[d]):+.2f} | {m['fn']} of {len(a)} ({ci(m['far_ci'])}) "
                       f"| {m['fp']} of {len(g)} ({ci(m['frr_ci'])}) | {pct(metrics.eer(g, a)[0])} | {metrics.roc_auc(g, a):.3f} "
                       f"| {times[d].mean():.3f} ± {times[d].std():.3f} s |")
    out += ["", "AASIST and wav2vec 2.0 are built to catch AI-generated speech, not replays, so their replay rows show a blind "
            f"spot, not a defect. The AASIST threshold is set so about {1 - MAX_FRR:.0%} of live people pass.", "",
            "## Charts", "", *[f"![{n}]({f})\n" for n, f in (
                ("Logins let in", "performance_comparison.png"), ("Score distributions", "score_distributions.png"),
                ("ROC curves, replays", "roc_curves.png"), *([("ROC curves, AI clones", "roc_curves_clones.png")] if set(cats) & datasets.AI else []), ("Error rates by threshold", "far_frr_curves.png"),
                ("Confusion matrices", "confusion_matrices.png"), ("Runtime", "runtime.png"))]]
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["source", "speaker"], default="source")
    p.add_argument("--folds", type=int, default=6)
    p.add_argument("--aggregation", choices=list(detect.AGGREGATIONS), default=config.AASIST_AGGREGATION)
    p.add_argument("--output", type=Path)
    args = p.parse_args()

    recordings = datasets.load_app()
    n_replay = sum(r.label in datasets.REPLAYED for r in recordings)
    if n_replay < 3 or not any(r.is_live for r in recordings):
        sys.exit("Need live recordings and at least 3 replays saved by the app. Record some in Test mode first.")
    if args.split == "speaker":
        recordings = datasets.with_impostor_speakers(recordings)
        split, split_name = datasets.folds(recordings, "speaker"), "leave-one-speaker-out cross-validation"
    else:
        n = min(args.folds, n_replay)
        split, split_name = datasets.folds(recordings, "source", n), f"{n}-fold cross-validation"
    out = args.output or ROOT / "experiments" / "comparison" / ("" if args.split == "source" else "by_speaker")
    out.mkdir(parents=True, exist_ok=True)

    scores, times, frames, lfcc_cfg, gmm_cfg = measure(recordings, args.aggregation)
    thresholds = judge(recordings, scores, times, frames, split, lfcc_cfg, gmm_cfg)

    labels = np.array([r.label for r in recordings])
    live = np.array([r.is_live for r in recordings])
    cats = [c for c in datasets.LABELS if (labels == c).any()]
    base = (scores["phrase"] >= config.LIVENESS_THRESHOLD) & (scores["speaker"] >= config.VERIFY_THRESHOLD)
    results, passed = {}, {}
    for e, (_, used) in EXPERIMENTS.items():
        ok = base.copy()
        for d in used:
            ok &= scores[d] >= thresholds[d]
        passed[e] = ok
        results[e] = {
            "accepted": {c: (int(ok[labels == c].sum()), int((labels == c).sum())) for c in cats},
            "overall": metrics.decision_metrics(ok[labels == "genuine"], ok[labels != "genuine"]),
            "time": times["phrase"] + times["speaker"] + sum(times[d] for d in used),
        }

    with open(out / "recordings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "label", "phrase_match", "speaker_score", "original_score", "original_threshold",
                    "multi_window_score", "multi_window_threshold", "wav2vec2_score", "wav2vec2_threshold", "replay_score", "replay_threshold",
                    *[f"experiment_{e}" for e in EXPERIMENTS]])
        for i, r in enumerate(recordings):
            w.writerow([r.recording_id, r.label, *(round(float(x), 4) for x in (
                scores["phrase"][i], scores["speaker"][i], scores["original"][i], thresholds["original"][i],
                scores["multi_window"][i], thresholds["multi_window"][i], scores["wav2vec2"][i],
                thresholds["wav2vec2"][i], scores["replay"][i], thresholds["replay"][i])),
                *("ACCEPT" if passed[e][i] else "REJECT" for e in EXPERIMENTS)])
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "configuration", "category", "let_in", "total", "ci_low", "ci_high", "mean_seconds"])
        for e, (name, _) in EXPERIMENTS.items():
            for c in cats:
                k, n = results[e]["accepted"][c]
                w.writerow([e, name, c, k, n, *(round(x, 4) for x in metrics.wilson(k, n)), round(results[e]["time"].mean(), 3)])

    # Error-rate charts need one attack group: replays, because that is what we have most of.
    attack = np.array([r.label in datasets.REPLAYED for r in recordings])
    live_s = {d: scores[d][live] for d in DETECTOR_NAMES}
    attack_s = {d: scores[d][attack] for d in DETECTOR_NAMES}
    plot_distributions(out, recordings, scores, thresholds)
    plot_roc(out, live_s, attack_s, "Replays", "roc_curves.png")
    ai = np.array([r.label in datasets.AI for r in recordings])
    if ai.any():
        plot_roc(out, live_s, {d: scores[d][ai] for d in DETECTOR_NAMES}, "AI clones", "roc_curves_clones.png")
    plot_error_curves(out, live_s, attack_s, thresholds, "Replays")
    plot_confusion(out, results)
    plot_comparison(out, results, cats)
    plot_runtime(out, times)
    text = report(recordings, scores, thresholds, times, results, cats, split_name, args)
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text.split("## Charts")[0])
    print(f"Wrote the report, CSVs and charts to {out}")


if __name__ == "__main__":
    main()
