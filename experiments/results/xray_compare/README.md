# X-ray: the defaults against BatchNorm statistics refreshed at each hospital

Script: `experiments/xray_compare.py` (protocol and choice rule in its docstring, fixed on 26 Dec 2026 before any
run). **Data: SIMULATED.** The platform's four simulated hospitals, 64x64 chest phantoms (not radiographs), data
seed 2024. FedAvg, the platform's EfficientNet-B3 from random initialisation (weight format unchanged), 2 local
epochs, batch 32, learning rate 0.003, no class weights, 8 rounds, seeds 0, 1, 2. Six processes in parallel, 2
threads each; 609-611 s per run for a, 665 s for b.

- **a**: defaults (how a live X-ray round scored the model before this change).
- **b**: the same, and before every evaluation each hospital refreshes the global model's BatchNorm statistics on
  its own training images (one pass, no gradient). Training, the weights sent and their average are as in a.

## Choice (validation only)

Validation: 20% of each hospital's training split (stratified, split seed 0), pooled: n = 150 (92 no finding,
58 finding). Score: mean validation macro-F1 over rounds 1-8. Rule: b is applied only if on every seed its score
is at least 0.05 above a's and its round-8 macro-F1 is not below a's.

Result (`python -m experiments.xray_compare summarize`): b is ahead by 0.143, 0.304 and 0.213 (seeds 0, 1, 2) and
higher at round 8 on every seed, so `"applied": "b"`, `"clearly_helps": true`. The platform now does this
(node evaluation and the agent's Predict window).

## Held-out, scored once after round 8

The platform's held-out split of each hospital, pooled: n = 250 (150 no finding, 100 finding). Confusion
matrix: rows true (no finding, finding), columns predicted.

| Candidate | Seed | Accuracy | Macro-F1 | Recall: no finding | Recall: finding | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- |
| a: defaults | 0 | 0.672 | 0.545 | 1.000 | 0.180 | [[150, 0], [82, 18]] |
| a: defaults | 1 | 0.656 | 0.652 | 0.640 | 0.680 | [[96, 54], [32, 68]] |
| a: defaults | 2 | 0.580 | 0.550 | 0.700 | 0.400 | [[105, 45], [60, 40]] |
| b: defaults + BatchNorm refreshed | 0 | 0.984 | 0.983 | 0.980 | 0.990 | [[147, 3], [1, 99]] |
| b: defaults + BatchNorm refreshed | 1 | 0.996 | 0.996 | 0.993 | 1.000 | [[149, 1], [0, 100]] |
| b: defaults + BatchNorm refreshed | 2 | 0.992 | 0.992 | 0.993 | 0.990 | [[149, 1], [1, 99]] |
| a: defaults | mean ± SD | 0.636 ± 0.049 | 0.582 ± 0.060 | 0.780 ± 0.193 | 0.420 ± 0.251 | |
| b: defaults + BatchNorm refreshed | mean ± SD | 0.991 ± 0.006 | 0.990 ± 0.006 | 0.989 ± 0.008 | 0.993 ± 0.006 | |

| Candidate | Seed | R1 | R2 | R3 | R4 | R5 | R6 | R7 | R8 | Score (mean R1-R8) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a: defaults | 0 | 0.380 | 0.380 | 0.380 | 0.380 | 0.380 | 0.380 | 0.380 | 0.558 | 0.402 |
| a: defaults | 1 | 0.380 | 0.380 | 0.380 | 0.380 | 0.380 | 0.713 | 0.710 | 0.689 | 0.502 |
| a: defaults | 2 | 0.380 | 0.279 | 0.380 | 0.380 | 0.380 | 0.653 | 0.612 | 0.577 | 0.455 |
| b: defaults + BatchNorm refreshed | 0 | 0.380 | 0.380 | 0.380 | 0.380 | 0.380 | 0.731 | 0.790 | 0.937 | 0.545 |
| b: defaults + BatchNorm refreshed | 1 | 0.380 | 0.417 | 0.831 | 0.936 | 0.972 | 0.972 | 0.958 | 0.979 | 0.805 |
| b: defaults + BatchNorm refreshed | 2 | 0.380 | 0.378 | 0.380 | 0.829 | 0.569 | 0.931 | 0.917 | 0.965 | 0.669 |

(Second table: validation macro-F1 per round. 0.380 = every image "No finding"; 0.279 = every image "finding".)

## What it shows

- With the saved statistics the model answers one class for every image for its first 5 to 7 rounds.
- With the refresh it tells the classes apart from round 3 (seed 1), 4 (seed 2) or 6 (seed 0). It does not help in
  the first rounds: seed 0 is unchanged for rounds 1-5.
- The main cause is stale BatchNorm statistics, not class imbalance: neither candidate uses class weights. The
  earlier experiment (`../xray_collapse/`) recalibrated the statistics on the pooled data of all hospitals and saw
  no gain; refreshing them at each hospital on its own images is what helps.
- Simulated images only: this says nothing about real radiographs. X-ray stays labelled experimental.
- Earlier X-ray numbers (experiment 1c, `docs/global_vs_local.md`, `docs/verification.md`, `../xray_collapse/`)
  were measured with the saved statistics. They are kept and marked "before the fix". The experiment harness still
  scores that way.

## Reproduce

```bash
python -m experiments.xray_compare run a 0 --threads 2   # one process per candidate (a, b) and seed (0, 1, 2)
python -m experiments.xray_compare summarize
```
