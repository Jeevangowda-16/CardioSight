# Standalone ECG inference

This pipeline uses the existing archived Keras checkpoint and preserves its
six independent exam-level outputs: `1dAVb`, `RBBB`, `LBBB`, `SB`, `AF`, and
`ST`. It does not convert these outputs to heartbeat classes.

## Inputs and preprocessing

The reference implementation specifies `(N, 4096, 12)` float32 input sampled
at 400 Hz, with values represented at a `1e-4 V` scale. Its HDF5 sequence
returns stored arrays directly; this pipeline does not filter, resample,
normalize, pad, or reorder leads.

All-zero records are rejected: a blank 4096x12 placeholder otherwise produces
very small scores that can look like zero in rounded UI output.

The reference documents conflicting orders for `AVL`, `AVF`, and `AVR`
between its README and the checkpoint/data archive READMEs. Therefore, HDF5
input must already use the channel order used when it was prepared for this
checkpoint. CSV input is accepted only as a numeric, headerless,
already-model-ready `(4096, 12)` signal. The pipeline does not guess units,
lead order, or missing-sample padding.

## Run

From this directory, on this machine, use the isolated environment created
after approval:

```powershell
$python = "$env:LOCALAPPDATA\CardioOraculum\ecg-venv\Scripts\python.exe"
& $python .\infer.py --input "..\..\data.zip" --checkpoint "..\..\model.zip" `
  --output "outputs\ecg_scores.csv" `
  --visualization "outputs\record_0_scores.png"
```

The default HDF5 member is `data/ecg_tracings.hdf5`; its dataset key is
`tracings`. The pipeline streams records in batches, extracts the checkpoint
member `model/model.hdf5` to a temporary directory, and removes temporary
files when inference exits. It writes one row per ECG to the scores CSV and,
when requested, saves score and waveform plots for the first record.

For one preprocessed signal, use `--input path\to\signal.csv`. No CSV headers
are accepted.

For six class-labeled upload examples from the bundled labeled archive, use
the files in `..\..\ecg_demo`. Each file is a headerless 4096-row x 12-lead
CSV; it is a research/demo input, not a clinical diagnosis.

## Dependencies

The isolated environment contains TensorFlow 2.15.0, Keras 2.15.0, h5py
3.10.0, NumPy 1.26.2, and matplotlib 3.10.9. The global Python interpreter
does not contain these dependencies. On another machine, install dependencies
only with explicit approval. See
[`VERIFICATION_REPORT.md`](VERIFICATION_REPORT.md) for the verification
results and remaining input-order limitation.
