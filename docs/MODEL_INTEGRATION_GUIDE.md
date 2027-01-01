# Model Integration Guide

## Runtime path

`app/ml/pipeline_runner.py` defines each model title, isolated Python executable, runner path, checkpoint paths, accepted suffixes, timeout, and upload limit.

## Add or replace a checkpoint

1. Obtain an architecture-compatible authorized checkpoint.
2. Place it at the existing path or add a new path to `ModelSpec`.
3. Update `validate_runtime` behavior only if the path changed.
4. Run the standalone runner directly.
5. Submit a smoke job through the backend.
6. Verify status, output shape, artifact download, and logs.
7. Update `MODEL_WEIGHTS.md`.

## ECG

The active integration uses `model.zip`; the standalone runner extracts `model/model.hdf5`. The legacy `ECGModelService` is separate and expects a direct HDF5 path.

## PULSE

The default ensemble uses five external fold paths. All five must exist. `--weights` accepts one or five weights only in the standalone CLI.

## EchoNet-Dynamic

EF and segmentation weights are separately configured. Both must be present for `task=both`.

## No behavior changes

Do not alter class labels, output shapes, thresholds, or preprocessing while replacing weights unless the frontend/API contracts are intentionally updated and tested.
