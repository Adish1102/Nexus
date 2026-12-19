# Model Version Comparison

Generated from the local MLflow registry (`mlflow.db`, ADR-029/030) by
`uv run python -m nexus.tracking.model_registry`. Every value is read
back from the store: run metrics are the exact floats logged by Task 5.4,
bundle/evidence digests are sha256 of the files frozen in each run's
artefact directory (shown truncated to 16 hex characters). Nothing is
retrained or recomputed (Rule 11); no timestamps appear (determinism rule).

## Registry overview

| model | versions | champion | latest bundle sha256 |
|---|---|---|---|
| nexus-churn | 2 | 2 | 284ff24c67e2d29f |
| nexus-clv | 2 | 2 | 1eb79c7e3430ebea |
| nexus-forecast | 2 | 2 | 36a43aae9e0e9758 |
| nexus-rfm | 2 | 2 | 574cbdc52a2b2b65 |

## nexus-churn

| version | run | bundle sha256 | evidence sha256 |
|---|---|---|---|
| 1 | 594bdca7 | 8d4f4c8e716980e7 | 92eb2a5f8c75bb41 |
| 2 | ef31cd08 | 284ff24c67e2d29f | 92eb2a5f8c75bb41 |

### Version 1 → 2

- metrics compared: 154 · identical: 154 · changed: 0
- bundle bytes: differ (`8d4f4c8e716980e7` vs `284ff24c67e2d29f`)

No metric changed between the two versions.

## nexus-clv

| version | run | bundle sha256 | evidence sha256 |
|---|---|---|---|
| 1 | c2756923 | efdd9e471fdb8523 | 55e7f4854b96e1ca |
| 2 | 9635173a | 1eb79c7e3430ebea | 20dc3e5e0af265f1 |

### Version 1 → 2

- metrics compared: 289 · identical: 267 · changed: 22
- bundle bytes: differ (`efdd9e471fdb8523` vs `1eb79c7e3430ebea`)

| metric | v1 | v2 | delta | direction | verdict |
|---|---|---|---|---|---|
| calibration.mean_p_calibrated_test | 0.00367437 | 0.00367437 | 1.73472e-18 | – | changed |
| calibration.mean_p_raw_test | 0.543628 | 0.543628 | 4.44089e-16 | – | changed |
| calibration.score_ratio_calibrated | 0.573522 | 0.573522 | 4.44089e-16 | – | changed |
| calibration.score_ratio_raw | 85.1547 | 85.1547 | 5.68434e-14 | – | changed |
| combined.calibration_ratio | 0.573522 | 0.573522 | 4.44089e-16 | – | changed |
| combined.deciles_0_.mean_score | 1.02841 | 1.02841 | 4.44089e-16 | – | changed |
| combined.deciles_1_.mean_score | 0.733722 | 0.733722 | 5.55112e-16 | – | changed |
| combined.deciles_2_.mean_score | 0.612319 | 0.612319 | 4.44089e-16 | – | changed |
| combined.deciles_3_.mean_score | 0.523785 | 0.523785 | 1.11022e-16 | – | changed |
| combined.deciles_4_.mean_score | 0.461204 | 0.461204 | 1.11022e-16 | – | changed |
| combined.deciles_5_.mean_score | 0.411833 | 0.411833 | 1.11022e-16 | – | changed |
| combined.deciles_6_.mean_score | 0.373404 | 0.373404 | 1.66533e-16 | – | changed |
| combined.deciles_7_.mean_score | 0.342714 | 0.342714 | 5.55112e-17 | – | changed |
| combined.deciles_8_.mean_score | 0.29959 | 0.29959 | 5.55112e-17 | – | changed |
| combined.deciles_9_.mean_score | 0.23362 | 0.23362 | 5.55112e-17 | – | changed |
| combined.mae | 1.3719 | 1.3719 | 2.22045e-16 | lower | regressed |
| combined.total_predicted_revenue | 16993.6 | 16993.6 | 1.09139e-11 | – | changed |
| value.test.ridge_value.mean_error | 24.7141 | 24.7141 | -4.26326e-14 | lower | improved |
| value.test.ridge_value.mean_predicted | 197.99 | 197.99 | -8.52651e-14 | – | changed |
| value.validation.ridge_value.mae | 118.814 | 118.814 | -2.84217e-14 | lower | improved |
| value.validation.ridge_value.mean_error | 10.2721 | 10.2721 | -1.95399e-14 | lower | improved |
| value.validation.ridge_value.mean_predicted | 177.359 | 177.359 | -2.84217e-14 | – | changed |

## nexus-forecast

| version | run | bundle sha256 | evidence sha256 |
|---|---|---|---|
| 1 | ea0ea9d2 | 36a43aae9e0e9758 | 263d04c46893c681 |
| 2 | 0e3c1821 | 36a43aae9e0e9758 | 263d04c46893c681 |

### Version 1 → 2

- metrics compared: 76 · identical: 76 · changed: 0
- bundle bytes: identical (`36a43aae9e0e9758`)

No metric changed between the two versions.

## nexus-rfm

| version | run | bundle sha256 | evidence sha256 |
|---|---|---|---|
| 1 | 8b240f51 | 1cf8b0e5ed9b49af | b370086fbd872aa2 |
| 2 | 441a90ae | 574cbdc52a2b2b65 | 1a9fa8536250e060 |

### Version 1 → 2

- metrics compared: 98 · identical: 93 · changed: 5
- bundle bytes: differ (`1cf8b0e5ed9b49af` vs `574cbdc52a2b2b65`)

| metric | v1 | v2 | delta | direction | verdict |
|---|---|---|---|---|---|
| selection_1_.inertia | 103700 | 103700 | 1.45519e-11 | – | changed |
| selection_4_.inertia | 51439.5 | 51439.5 | 7.27596e-12 | – | changed |
| selection_6_.inertia | 37733.4 | 37733.4 | -7.27596e-12 | – | changed |
| selection_7_.inertia | 33856.7 | 33856.7 | -7.27596e-12 | – | changed |
| selection_8_.inertia | 30077.9 | 30077.9 | 3.63798e-12 | – | changed |

## Notes

- A version is one logged training run; its source file lives under
  `mlruns/` and does not change when `models/*.joblib` is regenerated.
- The improved/regressed verdict is inferred from metric-name conventions
  (error-like names: lower is better; score-like names: higher is better).
  Metrics whose direction is not implied by their name are reported as
  `changed` without a verdict.
- Deltas are exact float differences; where both version columns render
  identically at 6 significant digits, the difference lies below the
  report's display resolution and is a last-bits artefact of retraining
  arithmetic rather than a different displayed value.
- Re-running the command is idempotent: already-registered runs are
  skipped, so the report stays byte-identical until a new run is logged.
