# Official fold-1 replication — pre-registration (2026-12-30)

Registered before any fold-1 execution. Purpose: test whether the alignment
effect and the headline error generalise beyond fold 0, and release the
single-fold cap (65) in the paper-power rubric if they do. The frozen fold-0
final test is already public (PR #76, ensemble test MAE 0.013588, n=26,551).

## Frozen design (no tuning on fold-1 anything)
- Backbone/head/alignment identical to the frozen fold-0 configuration
  (MACE-MH-1 `mp_pbe_refit_add` frozen descriptor, AtomRef fit on inner train
  only, same head hyperparameters, seeds 42/43/44, seed ensemble as final
  predictor). The three frozen config files are verified parameter-by-parameter
  by the runner; only the split fold changes to 1.
- Official Matbench fold 1 split: train pool = all non-test structures;
  fixed inner validation 5,000 and inner train 101,201 drawn with split_seed 42
  by the same nested procedure as fold 0 (`nested_fixed_val_indices`, fold=1).
- Controls at N=5,000 (nested subset of inner train, same validation):
  atomref vs none, 3 seeds each. Alignment coefficients for the control are fit
  on the N=5,000 subset residuals only, matching how the fold-0 ratio
  (none 0.114915 / atomref 0.020702 = 5.55x) was produced.
- Descriptor cache reuse is not label leakage, but no fold-1 test label may
  enter alignment fitting, head training, early stopping, or selection.
  Missing descriptors are extracted strict (any failure aborts; no partial
  evaluation).
- Single evaluation: validation results (controls + mainline) are written to
  `results.json` with `test_evaluated=false` before the fold-1 test set is
  loaded; the seed ensemble is then evaluated once on the official fold-1 test
  set (26,551 structures expected; a different count aborts). The runner
  refuses to re-run if `test_evaluated=true` already exists.

## Pre-registered judgment
Replication is supported only if both hold:
- (a) atomref/none ratio at N=5,000 (3-seed mean MAEs) >= 2.77x
  (approximately half the fold-0 ratio 5.55x, the same falsification bar used
  for the stage-A re-split), and
- (b) fold-1 ensemble test MAE <= 0.016306
  (fold-0 test ensemble MAE 0.013588 + 20%).

- If (a) fails: the alignment-effect generalisation claim is downgraded in the
  manuscript; the rubric generalisation dimension is cut, not raised.
- If (b) fails but (a) holds: the headline becomes fold-0-specific; both folds
  are reported, with no averaging away the worse fold.
- No re-selection, no hyperparameter change, no second test evaluation
  regardless of outcome. Overlap-conditional framing (MPtrj composition
  overlap) applies to fold 1 exactly as to fold 0; no leaderboard-rank claim.

## Execution
`scripts/run_mace_fold1.py` (unit tests in `tests/test_mace_fold1.py`) on
Kaggle (GPU T4 x2, Internet on), reusing the private descriptor-cache dataset;
fold-1 train includes the fold-0 test structures, whose descriptors are
extracted strict if absent from the cache.
