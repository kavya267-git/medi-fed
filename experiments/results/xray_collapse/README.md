# X-ray: why the federated model predicts "No finding", and what was tried

**Before the fix.** Everything below was measured with the BatchNorm statistics saved in the weights. Its
conclusion on the cause is corrected by `../xray_compare/README.md` (26 Dec 2026): refreshing the statistics at
each hospital on its own training images, rather than on the pooled data as `recal` does here, lifts held-out
macro-F1 after 8 rounds from 0.582 ± 0.060 to 0.990 ± 0.006 (3 seeds, simulated images), and the platform now
does so. The results here are kept as they were.

Script: `experiments/xray_collapse.py`. FedAvg over the four SIMULATED hospitals (64x64 chest phantoms, not
radiographs), the platform's EfficientNet-B3 from random initialisation, 2 local epochs, batch 32, as in a live
round. The global model is scored the way the platform scores it: eval mode, with the BatchNorm statistics
stored in the weights. Environment: the pinned packages (`experiments/environment.txt`; Python 3.13.2,
torch 2.15.0+cpu). Model seeds 0, 1 and 2 throughout.

Candidates: `current` (what a live X-ray round does: no class weights, learning rate 3e-3), `balanced` (class
weights), `recal` (BatchNorm statistics recalibrated on the pooled training data after each round),
`balanced+recal`, and `balanced+recal, lr 1e-3`.

## Runs

| Folder | Stage | Data | Candidates | Rounds | Threads per process |
| --- | --- | --- | --- | --- | --- |
| `select_10_rounds/` | selection | validation split, data seed 7, n = 250 (41% findings) | all five | 10 | 2 |
| `select_20_rounds/` | selection | the same validation split | `current`, `balanced+recal` | 20 | 1 |
| `test_20_rounds/` | held-out | held-out split, data seed 2024, n = 250 (40% findings) | `current`, `balanced+recal` | 20 | 1 |

The thread count changes the results (floating-point sums in a different order, and training that is sensitive
to that), so runs are compared only with runs of the same thread count. Example: `current`, validation
macro-F1 averaged over rounds 8-10 and seeds is 0.606 with 2 threads and 0.509 with 1 thread.

Each CSV has one row per candidate, seed and round: accuracy, macro-F1, recall per class, the share predicted
"finding" and the confusion matrix (rows: true no finding, true finding; columns: predicted no finding,
predicted finding).

## How the setting was chosen (validation data only)

Two rules were written down before the choice was made, and both are reported:

1. **The script's protocol** (its docstring, fixed before any run): the candidate with the best validation
   macro-F1 averaged over the last three rounds and all seeds. 10 rounds, rounds 8-10: `balanced+recal` 0.610,
   `balanced` 0.608, `recal` 0.607, `current` 0.606, `balanced+recal, lr 1e-3` 0.589 (seed SD 0.008-0.044): no
   real difference. 20 rounds, rounds 18-20: `balanced+recal` 0.694, `current` 0.682. Choice: `balanced+recal`,
   20 rounds.
2. **`SELECTION_RULE.md`**, written while the 20-round runs were at about round 16, to choose the number of
   rounds as well (3-round window, ties within 0.01 go to fewer rounds, then to `current`). Choice: `current`,
   round 19 (0.691). That file also records that a progress check printed part of the held-out logs (accuracy
   and part of the macro-F1 at rounds 14-16) a few minutes before it was written. Neither rule uses a held-out
   number.

## Held-out results (data seed 2024), mean and SD over seeds 0-2

| Setting | Round | Accuracy | Macro-F1 | Recall: no finding | Recall: finding |
| --- | --- | --- | --- | --- | --- |
| `balanced+recal` (rule 1's choice) | 20 | 0.653 (0.110) | 0.646 (0.119) | 0.504 (0.210) | 0.877 (0.040) |
| `current` (the platform's settings) | 20 | 0.732 (0.054) | 0.731 (0.054) | 0.638 (0.102) | 0.873 (0.046) |
| `current` (rule 2's choice) | 19 | 0.731 (0.030) | 0.728 (0.033) | 0.684 (0.027) | 0.800 (0.098) |
| `current` | 3 | 0.600 (0.000) | 0.375 (0.000) | 1.000 | 0.000 |
| `balanced+recal` | 3 | 0.600 (0.000) | 0.375 (0.000) | 1.000 | 0.000 |

Confusion matrices per seed (rows true, columns predicted; no finding first):

- `balanced+recal`, round 20: [[78, 72], [13, 87]], [[106, 44], [16, 84]], [[43, 107], [8, 92]]
- `current`, round 20: [[78, 72], [10, 90]], [[104, 46], [10, 90]], [[105, 45], [18, 82]]
- `current`, round 19: [[98, 52], [12, 88]], [[105, 45], [31, 69]], [[105, 45], [17, 83]]
- both settings, round 3, every seed: [[150, 0], [100, 0]]: every image "No finding"

Last round in which a run predicted one class only, per seed: validation `current` 12, 7, 4 and
`balanced+recal` 5, 4, 4; held-out `current` 6, 5, 4 and `balanced+recal` 7, 4, 5.

## Conclusion

- **Cause: too few rounds from random initialisation.** Every run predicts a single class ("No finding", the
  majority) for its first 4 to 12 rounds. The live system has trained one X-ray round and the demo seeds three,
  so the model the app uses is in that state. Stale BatchNorm statistics are not the main cause: recalibrating
  them does not change it.
- **Class weights and BatchNorm recalibration are not a fix.** At round 3 every setting still predicts
  "No finding" for all 250 held-out images. At round 20 the class-weighted variant is not better on held-out
  data (macro-F1 0.646 ± 0.119 against 0.731 ± 0.054) and varies more between seeds. The training settings stay
  as they are.
- **With about 20 rounds the model separates the classes** on these simulated images (held-out macro-F1 about
  0.73 with the platform's settings), which says nothing about real radiographs.
- **In the app**, X-ray is labelled experimental, and where the heat map is empty the agent shows and writes
  "No finding predicted, no heat map" instead of an all-blue overlay.

## Reproduce

```bash
# 10-round selection, one process per candidate (seeds 0-2 by default)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m experiments.xray_collapse select --configs current --threads 2 --out select_current.csv
# 20 rounds, one process per candidate and seed; the same with "test" for the held-out stage
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.xray_collapse select --configs current --seeds 0 --rounds 20 --threads 1 --out current_0.csv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.xray_collapse test --configs current --seeds 0 --rounds 20 --threads 1 --out current_0.csv
```

A 20-round run took about 65 minutes (about 200 s per round) on a laptop CPU shared by twelve such runs.
