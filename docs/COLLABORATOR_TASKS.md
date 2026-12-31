# Collaborator Task Assignments

## 1. Licensing and artifact owner

- Confirm redistribution licenses for every model weight and third-party source.
- Decide approved external storage for restricted weights and datasets.
- Populate missing source URL and license fields in `MODEL_WEIGHTS.md`.

## 2. ECG retraining

- Recover official dataset source and split.
- Recover or implement the exact training script and lead-order contract.
- Verify retrained strict loading and six class outputs.

## 3. CheXNet retraining

- Verify ChestX-ray14 acquisition and license.
- Implement repeatable training/evaluation scripts.
- Preserve 14-label order and ten-crop preprocessing.

## 4. PULSE retraining

- Acquire ACDC under the official terms.
- Document backbone, decoder, augmentation, split, loss, optimizer, scheduler, epochs, and folds.
- Recreate five-fold checkpoints and test integration.

## 5. AI-CAC retraining

- Obtain an authorized CT/coronary-calcium dataset.
- Define series selection and contrast exclusion rules.
- Implement training/evaluation and export a strict-compatible MONAI checkpoint.

## 6. EchoNet-Dynamic retraining

- Acquire the official EchoNet-Dynamic videos and split.
- Implement EF and LV training/resume/export workflows.
- Recompute normalization from the documented training set.

## 7. CardioGuide

- Rebuild evidence only from source material with permitted redistribution.
- Verify FAISS and reranker model revisions.
- Expand similarity-threshold and citation tests.

## 8. Security and operations

- Rotate any credentials found in Git history.
- Add CI secret scanning and dependency checks.
- Replace SQLite with managed persistence before production use.
