# Known Issues

## Security and privacy

- The repository contains no verified repository-wide license.
- Weight redistribution rights are not fully proven.
- Datasets and patient-like medical images must remain external or under explicit authorization.
- SQLite and inference logs can contain sensitive local data and are excluded by Git.

## Models

- Complete training scripts and training hyperparameters are missing or unverified for all five pipelines.
- Official dataset identities, downloads, splits, augmentation, and performance figures require verification.
- ECG lead order is uncertain in upstream documentation.
- EchoNet normalization is computed from the local 41-video TRAIN subset, not a full verified training corpus.
- Legacy ECG `ECGModelService` is separate from the active standalone ECG runner.
- AI-CAC excludes an ambiguous contrast case and only has demo verification evidence.
- PULSE, CheXNet, AI-CAC, and EchoNet no-accuracy claims are not equivalent to clinical validation.

## RAG

- Evidence corpus and FAISS/embedding artifacts are missing from a fresh clone.
- Provider credentials are optional and external.
- Similarity thresholds are not fully documented.
- The answer contract includes evidence and safety fields, but external provider grounding remains configuration-dependent.

## Repository

- Git LFS is configured in attributes but weights are not staged because redistribution licenses are not verified.
- Some local PDFs, datasets, media, notebooks, caches, virtual environments, and generated outputs remain excluded.
- Backend and CardioGuide dependencies are split across separate requirement files.
