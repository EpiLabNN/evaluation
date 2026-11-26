# Evaluation and comparison

**Shared responsibility.** Alan Lu coordinates runner integration; Alan and Kaining
Zhang check their estimators' results, Hassan Dakhil and Jaden Bongco check data and
simulation assumptions, and Nicolas Soltys prepares the findings for the report.
The proposal does not assign this directory an exclusive owner.

This directory measures how well both methods recover beta on the same unseen
outbreaks. The metric implementation and experiment runner are already available.

## Files and interfaces

| File or function | Purpose |
| --- | --- |
| `metrics.py` | MAE, RMSE, inference timing, and outbreak-size summaries. |
| `mean_absolute_error(y_true, y_pred)` | Primary error metric, in beta per day. |
| `root_mean_squared_error(y_true, y_pred)` | Additional error summary in the same units. |
| `evaluate_estimator(estimator, X, y)` | Metrics and warmed batch milliseconds per outbreak. |
| `subgroup_metrics(y_true, y_pred, counts, low_case_threshold=20)` | Errors for low-case and other outbreaks; an empty group has null MAE. |
| [../run_experiment.py](../run_experiment.py) | Runs both estimators and saves paired predictions and summaries. |

Inputs are matching beta targets, predictions, and `(n_outbreaks, 21)` reported
daily new-infection counts. Each estimator exposes `predict(X)`. Preserve the same
row order and outbreak identities when comparing methods or making figures.

## What the team should do next

- [ ] Agree on final seeds, the low-case threshold, reporting conditions, and the
  comparison protocol before inspecting final test results.
- [ ] Confirm training and preprocessing use training rows, settings are selected
  with validation rows, and both methods receive identical held-out test rows.
- [ ] After settings are frozen, run the agreed full 5,000-outbreak experiments
  across multiple seeds. Keep smoke runs separate from final evidence.
- [ ] Compare MAE and inference time; include RMSE and variation across seeds.
- [ ] Examine low-case outbreaks and the paired 50% reporting condition. Record
  the actual reporting rate and each method's assumed reporting rate.
- [ ] Check whether the neural network achieves at least 10% lower MAE using
  `100 * (baseline_MAE - neural_MAE) / baseline_MAE`. Report the result even if it falls short.
- [ ] Review unexpectedly large errors with the relevant component owner and
  hand the final tables, predictions, and interpretation to Nicolas.

## Run and inspect

Run from the EpiLab workspace root after the [shared setup](../README.md):

```powershell
# Small pipeline check
.\venv\Scripts\python.exe run_experiment.py --num-outbreaks 200 --epochs 20 --output-dir artifacts/smoke

# Example repeated-seed run; agree on settings before final evaluation
.\venv\Scripts\python.exe run_experiment.py --seeds 3346 3347 3348 --output-dir artifacts/repeated
```

Inspect `artifacts/repeated/summary.json` for across-seed means and population
standard deviations. Each `seed_<seed>/metrics.json` contains both reporting
conditions and subgroups; `predictions.csv` allows individual errors to be examined.
`run_settings.json` records settings, versions, and the timing protocol.

The sensitivity condition thins the same test reports from 70% to 50%; both methods
keep their original 70% calibration. Label any later retraining or correctly
recalibrated experiment separately. Inference time is a warmed batch average and
excludes training, imports, model loading, and file I/O. Record the hardware and
batch size when reporting performance.

## Handoffs and completion

[Data](../data/README.md) supplies counts, beta labels, splits, IDs, and metadata.
[Neural network](../neural_network/README.md) and [baseline](../baseline/README.md)
supply predictions and method assumptions. [Visualization](../visualization/README.md)
and [documentation](../docs/README.md) use the saved results.

This component is ready when both methods have a reproducible, fair comparison,
the tentative goal has an evidence-backed answer, and the reporting/low-case
limitations are documented. Coordinate any metric-key changes with the root runner
and figure/report consumers.
