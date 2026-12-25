# How often the update screening flags honest updates

The coordinator screens every incoming update with an Isolation Forest and flags it as unusual when its
score is above 0.6 (`backend/app/federated/screening.py`; `docs/methodology.md`, "Screening of incoming
updates"). Flags are advisory: a flagged update is still averaged. This run measures how often honest updates
are flagged. Nothing was tampered with, so **every flag here is a false alarm**.

## What was run

- `scripts/screening_false_flags.py`, on 25 December 2026, with the code at `421825d`. No later commit
  changes the code it runs.
- 15 honest FedAvg rounds of each model (EHR, ECG, X-ray, diabetes) on the four simulated demo hospitals.
  The nodes ran in-process with the platform's PyTorch models, a throwaway database and default round
  settings.
- Training seeds 0 and 1, run as two processes at the same time:

  ```
  python scripts/screening_false_flags.py --rounds 15 --seeds 0 --out scores_0.csv
  python scripts/screening_false_flags.py --rounds 15 --seeds 1 --out scores_1.csv
  ```

  `scores.csv` is the two files one after the other. `--seeds 0 1` runs both seeds in one process.
- Environment: the pinned requirements (Python 3.13.2, CPU PyTorch 2.15.0), 3 PyTorch threads per process.
- An update is scored only once 20 earlier updates of the same model exist. So rounds 1-5 are never scored,
  and each seed scores rounds 6-15 of 4 hospitals: 40 updates per model.
- Threshold 0.6, unchanged.

## Results

| Model | Scored | Flagged | Share flagged | Highest score | Flagged, seed 0 / seed 1 |
| --- | --- | --- | --- | --- | --- |
| EHR | 80 | 3 | 3.8% | 0.64 | 2 / 1 |
| ECG | 80 | 4 | 5.0% | 0.71 | 2 / 2 |
| X-ray | 80 | 10 | 12.5% | 0.66 | 4 / 6 |
| Diabetes | 80 | 16 | 20.0% | 0.69 | 7 / 9 |
| All | 320 | 33 | 10.3% | 0.71 | 15 / 18 |

- **Rounds:** 29 of the 80 scored rounds (36%) flagged at least one honest hospital.
- **Scores:** honest scores ranged from 0.40 to 0.71.
- **Concentration:** flags tend to repeat for the same hospital within a run. In seed 1, hospital C had 8 of
  the 9 diabetes flags; in seed 0, hospital A had all 4 X-ray flags. The per-hospital counts are in
  `scores.csv` (one row per scored update) and in the logs printed by the script.

## What this means

- **How often:** in a demo, a flag on an honest hospital is common: about one update in ten, and in
  roughly one scored round in three.
- **Margin:** in the final check, an update scaled ×25 scored 0.78. The highest honest score here was 0.71,
  so the gap between honest and tampered updates is small.
- **What a flag means:** look at this update. It does not say that the hospital is attacking. It is not a
  defence against poisoning, which is why flags stay advisory. Raising the threshold would hide some honest
  flags, but it would also come closer to the tampered score.
- **Limits:**
  - two seeds and 15 rounds per model;
  - simulated hospitals only;
  - no DP-SGD, and no missing values;
  - the history used for scoring grows from 20 to 56 updates over the run, so later rounds are scored
    against more history.
