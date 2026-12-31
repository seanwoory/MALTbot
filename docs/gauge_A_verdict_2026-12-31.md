# Candidate A (gauge-projection FT) verdict — 2026-12-31

Pre-registration: `docs/prereg_A_gauge_projection_2026-12-30.md` (merged PR #81).
Run: Kaggle seanwoory/notebookd5cb276469 Version 18 (scriptVersionId=390793318),
30 runs (5 arms x N=1,000/5,000 x seeds 42/43/44), 0 failed, test_evaluated=false.
Fixed validation set of 5,000 only; fold0/fold1 test not reopened.

## Results (validation MAE, 3-seed mean ± std)

| arm | N=1,000 | N=5,000 |
|---|---:|---:|
| none_ft | 4.708927 ± 0.000111 | 4.509478 ± 0.000281 |
| atomref_frozen_ft (Huang procedure) | 0.035272 ± 0.000048 | 0.031489 ± 0.000043 |
| gauge_ft | 0.035097 ± 0.000144 | 0.031484 ± 0.000174 |
| random_ft (negative control) | 0.035114 ± 0.000179 | 0.031510 ± 0.000175 |
| scalar_ft | 0.035109 ± 0.000141 | 0.031491 ± 0.000173 |

Per-seed values and paired statistics: `results/gauge_A_2026-12-31/analysis_from_grid_summary.json`.

## Pre-registered judgment

- KS1 (method): **fired — method discarded.** At N=5,000 gauge vs frozen
  relative improvement is 0.015%, far below the required 10%; the mean
  difference (4.8e-6) is 1/29 of the paired std (1.41e-4).
- KS2 (mechanism): **fired — mechanism claim discarded.** Random-subspace
  projection matches gauge projection (0.08% difference at N=5,000).
- KS4 (composition subspace): **fired.** Scalar projection matches gauge
  projection (0.02% difference).
- KS3 (offset-scan collapse law): not executed; separate stage, no claim.
- Pass condition not met: no second-backbone expansion, no full-scale run.

## Interpretation (recorded, not claimed as novelty)

On top of an aligned initialization, every projection variant gives the same
result: projection adds nothing beyond AtomRef alignment itself. The
equivalence is the finding; no method or mechanism novelty is claimed.

## Artifact status

Values were read from the Kaggle output `grid_summary.json` in the browser and
recomputed locally; single-file download failed twice, so per-run prediction
files have not yet been recomputed from raw preds. Judgment margins (0.015%
vs 10% required) make the conclusion insensitive to that gap, but raw-preds
recomputation remains an open bookkeeping item before manuscript citation.

Paper power (rubric v4): internal 47/100 · external —/10, unchanged. Candidate
A's forecast is removed; candidate B was already discarded 2026-12-30, so the
A+B narrative in its original form is not achievable.
