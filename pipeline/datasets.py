"""Find and label recordings for training, calibration and testing.

Sources:
  app            recordings the app saved (experiments/audio + experiments/login_log.csv)
  local          data/genuine, data/impostor, data/ai_clone, data/replay, data/replay_ai
                 with an optional data/metadata.csv
  asvspoof2019   ASVspoof 2019 Physical Access (train / dev / eval partitions)
  asvspoof2021   ASVspoof 2021 Physical Access (evaluation only)

Nothing is downloaded automatically: the official sets are tens of gigabytes.
See docs/detection.md for links and folder layouts.
"""
import csv
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from pipeline import config

LABELS = ("genuine", "impostor", "ai_clone", "replay", "replay_ai")
LIVE = {"genuine", "impostor"}            # a real person at the microphone
REPLAYED = {"replay", "replay_ai"}        # came out of a loudspeaker
AI = {"ai_clone", "replay_ai"}            # made by a voice cloner
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg"}

APP_LABELS = {
    "Genuine": "genuine", "Impostor": "impostor", "Other": "impostor", "L1 Replay": "replay",
    "L2 AI clone": "ai_clone", "L2 AI clone (played)": "replay_ai",
}


@dataclass(frozen=True)
class Recording:
    path: Path
    label: str
    recording_id: str
    speaker: str = ""            # who is heard, if known
    source_id: str = ""          # recordings made from the same original share this
    partition: str = ""          # "train", "dev", "eval" or "" if not assigned
    microphone: str = ""
    playback_device: str = ""
    room: str = ""
    generator: str = ""          # voice-cloning model
    claimed: str = ""            # app only: who they logged in as
    phrase: str = ""             # app only
    transcript: str = ""         # app only

    def __post_init__(self):
        if self.label not in LABELS:
            raise ValueError(f"{self.recording_id}: unknown label {self.label!r}. Use one of {', '.join(LABELS)}.")

    @property
    def group(self) -> str:
        """Recordings with the same group must never be split across train and test."""
        return self.source_id or self.recording_id

    @property
    def is_live(self) -> bool:
        return self.label in LIVE


# ---------------------------------------------------------------- team recordings
def load_local(root: Path = config.DATA_DIR) -> list[Recording]:
    """data/<label>/**/*.wav, plus optional data/metadata.csv with a `file` column
    (path relative to data/) and any of: speaker_id, source_id, partition,
    microphone_device, playback_device, room, generator."""
    root = Path(root)
    meta, meta_file = {}, root / "metadata.csv"
    if meta_file.exists():
        with open(meta_file, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if "file" not in (reader.fieldnames or []):
                raise ValueError(f"{meta_file} needs a 'file' column.")
            meta = {Path(row["file"]).as_posix(): row for row in reader}
    out = []
    for label in LABELS:
        for path in sorted((root / label).rglob("*")):
            if path.suffix.lower() not in AUDIO_EXTS:
                continue
            rel = path.relative_to(root).as_posix()
            row = meta.pop(rel, {})
            get = lambda k: (row.get(k) or "").strip()
            out.append(Recording(
                path, label, rel, speaker=get("speaker_id"), source_id=get("source_id"),
                partition=get("partition"), microphone=get("microphone_device"),
                playback_device=get("playback_device"), room=get("room"), generator=get("generator"),
            ))
    if meta:
        print(f"WARNING: {len(meta)} file(s) in {meta_file.name} don't exist, e.g. {next(iter(meta))}")
    return out


def load_app(log_file: Path = config.LOG_FILE, audio_dir: Path = config.ATTEMPT_AUDIO_DIR) -> list[Recording]:
    """Recordings saved by the app, labeled from the login log (the log is the truth: the
    folder a file sits in is ignored, so fixing a label only means fixing the log)."""
    files = {p.stem: p for p in sorted(Path(audio_dir).rglob("*")) if p.suffix.lower() in AUDIO_EXTS}
    out = []
    if not Path(log_file).exists():
        return out
    with open(log_file, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stem = f"{row['time'].replace(':', '-')}_{row['claimed_user']}"
            label = APP_LABELS.get(row["attempt_type"])
            if stem in files and label:
                out.append(Recording(
                    files.pop(stem), label, stem, claimed=row["claimed_user"],
                    speaker="" if label == "impostor" else row["claimed_user"],
                    phrase=row["phrase"], transcript=row["transcript"],
                ))
    if files:
        print(f"WARNING: {len(files)} saved recording(s) have no labeled row in {Path(log_file).name}")
    return out


def with_impostor_speakers(recordings: list[Recording], min_score: float = config.VERIFY_THRESHOLD) -> list[Recording]:
    """Impostor rows don't say who was speaking. Fill it in from the closest voiceprint,
    so a speaker-disjoint split really is speaker-disjoint."""
    from pipeline.enroll import enrolled_users, load_voiceprint
    from pipeline.verify import embed, similarity
    from preprocessing.preprocess import preprocess

    prints = {u: load_voiceprint(u) for u in enrolled_users()}
    out = []
    for r in recordings:
        if not r.speaker and prints:
            e = embed(preprocess(r.path))
            who, score = max(((u, similarity(e, v)) for u, v in prints.items()), key=lambda x: x[1])
            r = replace(r, speaker=who if score >= min_score else f"unknown-{r.recording_id}")
        out.append(r)
    return out


# ---------------------------------------------------------------- ASVspoof
def _find(root: Path, pattern: str, what: str) -> Path:
    if not Path(root).exists():
        raise FileNotFoundError(f"{root} doesn't exist. See docs/detection.md for how to download {what}.")
    hits = sorted(Path(root).rglob(pattern))
    if not hits:
        raise FileNotFoundError(f"No {pattern} under {root}. See docs/detection.md for the folder layout.")
    return hits[0]


def _collect(rows, folder: Path, missing: str) -> list[Recording]:
    """rows = (trial id, key, Recording fields). Checks labels and that audio files exist."""
    present = {p.stem: p for p in folder.iterdir()} if folder.exists() else {}
    out, absent = [], []
    for trial, key, fields in rows:
        if key not in ("bonafide", "spoof"):
            raise ValueError(f"{trial}: label is {key!r}, expected bonafide or spoof. Is this a CM protocol file?")
        if trial not in present:
            absent.append(trial)
            continue
        out.append(Recording(present[trial], "genuine" if key == "bonafide" else "replay", trial, **fields))
    if absent:
        message = f"{len(absent)} of {len(absent) + len(out)} recordings listed in the protocol are missing from {folder} (e.g. {absent[0]})"
        if missing == "error" or not out:
            raise FileNotFoundError(message)
        print(f"WARNING: {message}. Continuing without them.")
    return out


def load_asvspoof2019_pa(partition: str, root: Path = config.ASVSPOOF2019_PA, missing: str = "skip") -> list[Recording]:
    """Protocol lines look like:  PA_0079 PA_T_0000001 aaa - bonafide
    (speaker, recording, environment, attack, key)."""
    if partition not in ("train", "dev", "eval"):
        raise ValueError("partition must be train, dev or eval")
    protocol = _find(root, f"ASVspoof2019.PA.cm.{partition}.tr?.txt", "ASVspoof 2019 PA")
    rows = []
    for n, line in enumerate(protocol.read_text().splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"{protocol.name} line {n}: expected 5 columns, found {len(parts)}")
        speaker, trial, room, attack, key = parts
        rows.append((trial, key, dict(speaker=speaker, partition=partition, room=room,
                                      playback_device="" if attack == "-" else attack)))
    return _collect(rows, _find(root, f"ASVspoof2019_PA_{partition}", "ASVspoof 2019 PA") / "flac", missing)


def load_asvspoof2021_pa(root: Path = config.ASVSPOOF2021_PA, subset: str = "eval", missing: str = "skip") -> list[Recording]:
    """Key file PA/CM/trial_metadata.txt, 12 columns:
    speaker trial asv_room asv_mic distance attacker_room attacker_mic attacker_distance
    attacker_to_speaker key trim subset"""
    protocol = next((p for p in sorted(Path(root).rglob("trial_metadata.txt")) if p.parent.name == "CM"), None) \
        if Path(root).exists() else None
    if protocol is None:
        raise FileNotFoundError(f"No CM/trial_metadata.txt under {root}. See docs/detection.md for the folder layout.")
    rows = []
    for n, line in enumerate(protocol.read_text().splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 12:
            raise ValueError(f"{protocol.name} line {n}: expected 12 columns, found {len(parts)}. Is this the PA key file?")
        if parts[11] == subset:
            rows.append((parts[1], parts[9], dict(speaker=parts[0], partition="eval", room=parts[2],
                                                  microphone=parts[3], playback_device="")))
    if not rows:
        raise ValueError(f"No trials in subset {subset!r}.")
    return _collect(rows, _find(root, "ASVspoof2021_PA_eval", "ASVspoof 2021 PA") / "flac", missing)


# ---------------------------------------------------------------- splitting
def folds(recordings: list[Recording], by: str = "source", n: int = 5, seed: int = config.RANDOM_SEED) -> list[np.ndarray]:
    """Test-set indices for cross-validation, with no leakage between train and test.

    source:  recordings made from the same original stay together, and every fold gets its
             share of live and replayed clips.
    speaker: one fold per speaker, so the test speaker is never heard in training.
    """
    if by == "speaker":
        unnamed = [r.recording_id for r in recordings if not r.speaker]
        if unnamed:
            raise ValueError(f"{len(unnamed)} recording(s) have no speaker, e.g. {unnamed[0]}")
        who = np.array([r.speaker for r in recordings])
        return [np.flatnonzero(who == s) for s in np.unique(who)]
    if by != "source":
        raise ValueError("by must be source or speaker")
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(recordings):
        groups.setdefault(r.group, []).append(i)
    rng = np.random.default_rng(seed)
    out = [[] for _ in range(n)]
    # Deal each label out like cards, so every fold has some of everything.
    by_label: dict[str, list[list[int]]] = {}
    for members in groups.values():
        by_label.setdefault(min(recordings[i].label for i in members), []).append(members)
    start = 0
    for label in sorted(by_label):
        for j, k in enumerate(rng.permutation(len(by_label[label]))):
            out[(start + j) % n].extend(by_label[label][k])
        start += len(by_label[label])
    return [np.array(sorted(f)) for f in out if f]


def balanced_subset(recordings: list[Recording], per_class: int, seed: int = config.RANDOM_SEED) -> list[Recording]:
    """Small training mode: the same number of live and replayed clips, picked at random."""
    rng = np.random.default_rng(seed)
    keep = []
    for live in (True, False):
        pool = [r for r in recordings if r.is_live == live]
        keep += [pool[i] for i in sorted(rng.permutation(len(pool))[:per_class])]
    return keep


def load(source: str, partition: str = "") -> list[Recording]:
    if source == "app":
        return load_app()
    if source == "local":
        recs = load_local()
        return [r for r in recs if not partition or r.partition == partition]
    if source == "asvspoof2019":
        return load_asvspoof2019_pa(partition or "eval")
    if source == "asvspoof2021":
        return load_asvspoof2021_pa()
    raise ValueError(f"Unknown source {source!r}")


def progress(items, label: str):
    """Count through a list on one line of the terminal."""
    total = len(items)
    for i, item in enumerate(items, 1):
        if i == total or i % max(1, total // 100) == 0:
            print(f"\r{label}: {i}/{total}", end="" if i < total else "\n", file=sys.stderr, flush=True)
        yield item
