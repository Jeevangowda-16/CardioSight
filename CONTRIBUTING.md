# Contributing

## Principles

- This repository is a research prototype, not a medical device.
- Do not submit identifiable patient information or private datasets.
- Preserve existing model weights and inference behavior unless a documented, tested change is approved.
- Never commit `.env`, API keys, database credentials, private keys, or real medical records.
- Use HTTPS and verify upstream licenses before redistributing code or model weights.

## Development setup

Follow [README.md](README.md) and [MASTER_PROJECT_CONTEXT.md](MASTER_PROJECT_CONTEXT.md).

## Validation

Before a pull request:

```powershell
Set-Location .\CardioSight\frontend
npm ci
npm run build

Set-Location ..\backend
py -3.10 -m pytest tests

Set-Location ..\..\CARDIO_GUIDE
py -3.10 -m pytest tests
```

Run only standalone model smoke tests relevant to the files changed. Do not start retraining or download clinical datasets.

## Commit scope

Keep commits focused. Documentation or weight-manifest changes must not be mixed with credential or patient-data changes.
