# data/ (local only, not committed)

    data/raw/<member>/       original enrollment recordings
    data/processed/<member>/ output of preprocessing/preprocess.py
    data/asvspoof/           small subset of ASVspoof 2019 LA (real + fake)
    data/samples/            a few clips for quick inference tests

Optional, for the detection experiments (see docs/detection.md):

    data/genuine/  data/impostor/  data/ai_clone/  data/replay/  data/replay_ai/
    data/metadata.csv        speaker, device and source of each recording
    data/asvspoof2019_pa/    ASVspoof 2019 Physical Access (replays)
    data/asvspoof2021_pa/    ASVspoof 2021 Physical Access (final testing only)
