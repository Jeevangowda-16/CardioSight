# ECG upload demo files

Upload one CSV at a time in CardioSight's ECG Analysis page. Each file is a
headerless, model-ready 4096 x 12 signal from the bundled labeled ECG archive.
The selected record has only the named class marked positive in the archive's
gold-standard labels.

| File | Archive record | Gold-standard class | Verified model score |
| --- | ---: | --- | ---: |
| `1dAVb.csv` | 77 | 1dAVb | 64.8% |
| `RBBB.csv` | 330 | RBBB | 86.0% |
| `LBBB.csv` | 302 | LBBB | 90.7% |
| `SB.csv` | 721 | SB | 69.5% |
| `AF.csv` | 120 | AF | 94.0% |
| `ST.csv` | 687 | ST | 82.3% |

These are research/demo examples, not clinical advice or diagnoses. The
source materials disagree about the ordering of three limb leads, so use
these prepared examples only with the bundled model; do not treat them as
guidance for preparing new recordings.
