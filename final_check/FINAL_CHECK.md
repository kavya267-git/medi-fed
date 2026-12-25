# MediFed: final pre-submission check

Branch `final-check`, started from `d0d6cf8` (the tip of `feature/gradcam-vaccine-dpsgd`), checked on
24-25 December 2026. Every fix is its own commit on `final-check`. Nothing has been pushed, and nothing has been
merged into `hospital-onboarding` or `main`.

## 1. Summary

**Verdict: ready to submit once you have made the decisions in section 9. No blocking bug is open.**

- All test suites pass. The two baseline problems were a failure that depended on the date and a skip
  caused by an environment variable; both are fixed.
- All 70 API endpoints behave as documented, and role access matches `docs/permissions.md`.
- Every federated learning path works end to end, both in-process and with 4 separate node processes:
  secure aggregation, DP-SGD, rejecting tampered updates, Aggregate now / Finalize / Cancel, and a dropped
  node.
- Forecasting and PIMA reproduce the documented numbers exactly. The ECG experiments did not reproduce
  from the current code. That is now fixed and checked, and no documented number changed.
- 13 bugs were fixed, each with a regression test where one fits. The open items are design decisions or
  minor.

Top 5 issues:

1. **The X-ray model predicts one class only.** The seeded global X-ray model answers "No finding" for every
   image, so Grad-CAM on a real radiograph gives an empty heat map. Cause: stale BatchNorm running
   statistics in eval mode, not a code bug (section 3, O1). The agent now says when a map is empty
   (`f7f56b3`). The fix itself is your decision; until then, avoid an X-ray Grad-CAM demo with the seeded
   model.
2. **The ECG results could not be reproduced from the current code.** `37a878d` changed two things the
   experiments relied on:
   - the harness trained CNN-BiLSTM+RR for every ECG config, including the ones reported with the plain
     CNN-BiLSTM (fixed in `f46f016`, tests in `a857cdf`);
   - RR inputs were clipped to 0.2-4.0, which changed 1f's inputs for 49 beats (fixed in `affb3a7`).

   Both fixes were checked against the commits that produced the results.
3. **The results depend on exact library versions, but `backend/requirements.txt` is unpinned.** PIMA
   TabNet reproduces exactly on torch 2.15.0 / scikit-learn 1.9.1. On torch 2.16.0 / scikit-learn 1.10.0
   it gives 0.780 / 0.738 / 0.781 instead of 0.767 / 0.754 / 0.804. Decision: pin the versions or
   document them.
4. **The agent points at you personally.**
   - Its built-in server address (`hospital_agent/medifed_agent/defaults.py:6`) is your personal
     Tailscale Funnel URL, which contains your first name.
   - The dashboard's download link (`frontend/src/utils/constants.js:149`) still points at the
     `agent-v1.1.0` release, while the agent is 1.5.0.
5. **DP-SGD still invites hospitals that are out of budget.** A round can then fail with too few updates
   while the hospitals that did train still spend ε. In the live check, hospital A went to ε 9.24 on a
   round that failed. Decision: stop inviting them, or leave it as is.

## 2. Pass / fail per step

| Step | Result | Notes |
| --- | --- | --- |
| 1. Setup and tests | PASS after fixes | Clean venv and `npm install --legacy-peer-deps` OK. Baseline: 1 failure (date-dependent) and 1 skip (env leak), both fixed (`8291a06`, `43b5b49`). ruff passes except 33 style findings in two plotting scripts. There is no frontend linter (`npm run lint` does not exist). `npm run build` OK, with one warning: the JS chunk is 1.3 MB (390 kB gzipped). |
| 2. Run it like a user | PASS | Seed (3 rounds) and precompute OK. 407 page views: 11 accounts × 19 signed-in pages, plus login and register signed out, in light, dark and 390 px mobile. No script errors and no "undefined" / "NaN" / "null" text. Role access matches `docs/permissions.md`, and refused pages show a clear "You do not have access to this". One UI bug fixed (`43af126`); 3 minor mobile layout items and a three.js console warning open (O6–O9). |
| 3. All 70 endpoints | PASS | 70 / 70; table in section 6. No 5xx. A wrong, revoked or other hospital's node token gives 403. `permissions.py`, `docs/permissions.md` and `docs/api.md` now agree; `docs/api.md` lacked 6 endpoints (`cb049b9`). |
| 4. FL end to end | PASS | A round per modality completes with a model version and SHA-256. Secure aggregation matches FedAvg (max diff 1.49e-8). Two hospitals are refused; a dropped node fails cleanly. DP-SGD budget fixed (`b1f514a`). Tampered updates are rejected; the Isolation Forest flags an odd update but also honest ones (O4). Aggregate now / Finalize / Cancel work and are audited. External mode with 4 `run_hospital_node.py` processes completes, including secure aggregation and a killed node. |
| 5. Known bugs | 3 fixed, 1 explained | Vaccine "Set by undefined" fixed (`9570629`), DP-SGD budget fixed (`b1f514a`). X-ray collapse explained, not fixed (design decision, O1). Grad-CAM works and is aligned; the empty-map case is now explained to the user (`f7f56b3`). |
| 6. Analytics | PASS | For one region and by hand: hotspots, forecast choice and intervals, vaccine plan and bed projection all match the API. No counts of 1–4 are shown anywhere. CSV and PDF downloaded and opened; one fix (`9ad961b`), two minor items (O10, O11). |
| 7. Agent from source | PASS | Token, data check, import, a round per modality, Predict (EHR, ECG, X-ray Grad-CAM) and Evaluate all work. The token is kept in the system credential store and appears in no log or file. `build_agent.py` was not run; the spec and the release workflow look correct. |
| 8. Security | PASS with notes | No secrets in the repo; only an old Supabase anon key in history, which you judged harmless. The controls in section 8 are in place. Open advisories: Pillow (no fix released) and jsdom / parse5 (test-only). |
| 9. Docs and reproducibility | PASS after fix | The quick start works on a clean clone. Forecasting and PIMA reproduce exactly; ECG reproduces after `f46f016` and `affb3a7` (section 7). 8 docs no longer match the code (section 7.3). |

## 3. Bugs

### Fixed (on `final-check`)

| # | Bug | Where | How to reproduce (before the fix) | Commit |
| --- | --- | --- | --- | --- |
| F1 | Vaccine Planning shows "Set by undefined" | `backend/app/analytics/vaccine_service.py`, `frontend/src/pages/VaccinePlanning.jsx` | Sign in as admin once a forecast exists and open Vaccine planning. The plan's bare `settings` numbers replaced the stored row, so `is_default` and `updated_by` were missing. | `9570629` |
| F2 | DP-SGD budget: the page showed budget left while hospitals declined, and showed nothing after a database reset | `backend/app/services/privacy_service.py`, `ml/training/hospital_node.py`, `backend/app/services/views.py`, `frontend/src/pages/HospitalDetail.jsx` | Run diabetes DP rounds with σ 1.1 and max ε 10. Hospitals C and D decline at ε 8.91 and 9.50, but `/api/privacy/budget` reports them as not exhausted, because a hospital stops just below the cap. | `b1f514a` |
| F3 | `test_options_and_hotspots` fails from mid-December | `backend/tests/conftest.py` | `pytest backend/tests` after about 14 December: the simulated data ends in the dengue season's low. | `8291a06` |
| F4 | The PyTorch DP-SGD test is skipped in a root pytest run | `ml/tests/test_dp_sgd.py` | Run `pytest` from the root. The backend conftest sets `ML_BACKEND=numpy-reference` for the whole session, so the test skips. | `43b5b49` |
| F5 | `/api/vaccine/plan` returns `week_start: null` for every week | `backend/app/analytics/vaccine_service.py` | Call `GET /api/vaccine/plan` with a stored ensemble forecast. | `9ad961b` |
| F6 | `allow_pickle=True` when loading hospital `.npz` files | `scripts/global_vs_local.py` (and made explicit in `ml/prediction/ecg.py`, `ml/prediction/xray.py`, `experiments/mitdb.py`) | Read the code: a pickled array in such a file can run code. | `3f4a2f0` |
| F7 | `docs/api.md` lacks 6 of the 70 endpoints | `docs/api.md` | Compare it with the OpenAPI schema: the secagg key pair, vaccine plan and settings, and privacy budget are missing. | `cb049b9` |
| F8 | Vulnerable frontend packages: vite (critical: dev-server exposure), axios (moderate), ws (high) | `frontend/package-lock.json` | `npm audit` | `4583b91` |
| F9 | ruff errors: import order, an unused import, B904 | 10 files | `ruff check .` | `df8dead` |
| F10 | The agent's X-ray Predict shows an empty heat map as if it were a result | `ml/prediction/xray.py` | Predict a real radiograph with the seeded global X-ray model: the overlay is plain, with no explanation. | `f7f56b3` |
| F11 | A health officer opening Federated Learning sees "Your role can follow rounds" and "You do not have access to this" at once | `frontend/src/pages/FederatedLearning.jsx` | Sign in as officer_north and open `/federated`. | `43af126` |
| F12 | ECG experiments train CNN-BiLSTM+RR although their results were produced with CNN-BiLSTM | `experiments/harness.py`, 11 configs in `experiments/configs/` | `run_experiment.py experiments/configs/mitbih_ecg_noniid.yaml`: α=∞, seed 0, FedAvg gives 0.845, which is outside the claimed 0.834 ± 0.005 (at most 0.840 for any single seed). | `f46f016`, tests `a857cdf` |
| F13 | Experiment 1f no longer reproduces: the platform's RR clip (0.2-4.0, added in `37a878d`) also applies to the experiment, which was run on the raw RR values | `experiments/harness.py`, `experiments/configs/mitdb_patientwise_rr.yaml` | Run 1f, seed 0, FedAvg: round 20 gives 0.442, not the reported 0.485. | `affb3a7` |

### Open

| # | Issue | Where | How to reproduce | Status |
| --- | --- | --- | --- | --- |
| O1 | The global X-ray model predicts one class only. Grad-CAM on a real image is empty. | `ml/xray/`, the federated X-ray model | `seed_demo.py --rounds 3`: X-ray acc 0.600 and F1 0.000 in every round. A diagnostic run (not in the repo) gives the details below this table. | Design decision (section 9). Already noted in `docs/verification.md`, which gives a different cause (random weights, 64×64 images). |
| O2 | DP-SGD: out-of-budget hospitals are still invited, and the rest spend ε on a round that then fails | coordinator round start | 8 diabetes DP rounds (σ 1.1, max ε 10): in round 8, B declines, the round fails with "Only 1 valid update(s)", and A still goes to ε 9.24. | Design decision |
| O3 | Version drift: experiment numbers change with library versions | `backend/requirements.txt` (`torch>=2.2`, `scikit-learn>=1.4`) | Run `python -m experiments.pima` on torch 2.16 / scikit-learn 1.10. | Decision (pin or document) |
| O4 | The Isolation Forest also flags honest updates | `backend/app/federated/screening.py` (`SCORE_THRESHOLD = 0.6`) | After 20 or more updates, a 25× update scores 0.78 (flagged, correct), but honest hospital_d scores 0.63 and hospital_b 0.62, so they are flagged too. | Advisory only; decision |
| O5 | The agent's built-in server address contains your name, and the download link is for agent-v1.1.0 | `hospital_agent/medifed_agent/defaults.py:6`, `frontend/src/utils/constants.js:149` | Read the files. | Your decision |
| O6 | Mobile, Hospital detail: the chart legend overlaps the "100%" axis label | `frontend/src/pages/HospitalDetail.jsx` | 390 px, manager_a | Minor |
| O7 | Mobile header: "Sign out" wraps onto two lines | `frontend/src/components/layout/AppShell.jsx` | 390 px, any account | Minor |
| O8 | Mobile, Hospitals: the page is sometimes 398 px wide on a 390 px screen (the first card is about 8 px too wide) | `frontend/src/pages/Hospitals.jsx` | 390 px; seen in 2 of 4 measurements, cause not pinned down | Minor |
| O9 | The login page logs a three.js warning, "THREE.Clock … use THREE.Timer" | login background | Open `/login` with the console open | Minor (a warning, not an error) |
| O10 | The situation report CSV has no UTF-8 BOM, so Excel may show "–" as "â€“" | `/api/officer/situation.csv` | Open the CSV in Excel | Minor |
| O11 | The situation report PDF's "Note" column cuts text mid-word ("…the weeks befor") | `/api/officer/situation.pdf` | Download as officer_north | Minor |
| O12 | The agent's saved X-ray overlay is only 64×64, and non-square images are stretched | `ml/prediction/xray.py` | Predict a 1929×2207 radiograph | Minor |
| O13 | `run_experiment.py` accepts a non-FL config: given the forecasting YAML, it silently runs a default simulated-ECG experiment | `scripts/run_experiment.py`, `experiments/harness.py` | `python scripts/run_experiment.py experiments/configs/surveillance_forecasting.yaml` (the right command is `python -m experiments.forecasting …`). A later rebuild of RESULTS.md then fails with `KeyError: 'variants'` and overwrites that folder's `summary.csv`. | Minor; tell readers the right entry points (section 7.3) |
| O14 | Advisories with no fix in range | Pillow 13.0.0 (GHSA-rr9w-vmjp-9cg9, ImageMath, not used); jsdom / parse5 (test-only) | `pip-audit`; `npm audit --registry=https://registry.npmjs.org` | Wait for Pillow; jsdom 29 is a major bump (decision) |

**O1 details:** FedAvg on the 4 simulated hospitals, pooled held-out n = 250, finding share 0.41.

- **lr 0.003, seed 0:** the model flips between all "no finding" (acc 0.592, macro-F1 0.372) and all
  "finding" (0.408 / 0.290).
- **Balanced class weights:** the same weights score 0.584 / 0.557 in eval mode but 0.804 / 0.800 with
  per-batch BatchNorm statistics.
- **lr 0.0003, seeds 0 and 1:** all "no finding" in all 12 rounds.

## 4. Test counts

| Suite | Before (`d0d6cf8`) | After (`affb3a7`) |
| --- | --- | --- |
| `pytest` (root) | 555 passed, 1 failed, 1 skipped (557) | 562 passed, 0 failed, 0 skipped |
| `pytest backend/tests` | 275 passed, 1 failed (276) | 277 passed (run at `43b5b49`; no backend change since) |
| `npm test` (vitest) | 135 passed (16 files) | 138 passed (16 files; run at `43af126`; no frontend change since) |

The task expected 556 passed + 1 skipped, 276 and 135. The difference at baseline is F3 (the date) and
F4 (the skip). The warnings are third-party and harmless:

- statsmodels convergence and estimation warnings while fitting forecasts;
- Starlette deprecation warnings about httpx in `TestClient` and its `timeout` argument.

## 5. FL end to end: details

**Seeded demo** (`seed_demo.py --rounds 3`), accuracy / F1 per round:

| Modality | Round 1 | Round 2 | Round 3 |
| --- | --- | --- | --- |
| EHR | 0.820 / 0.000 | 0.823 / 0.026 | 0.837 / 0.384 |
| ECG | 0.757 / 0.394 | 0.837 / 0.526 | 0.885 / 0.716 |
| X-ray | 0.600 / 0.000 | 0.600 / 0.000 | 0.600 / 0.000 |
| Diabetes | 0.668 / 0.000 | 0.684 / 0.090 | 0.725 / 0.391 |

**Secure aggregation**

- With real EHR updates from 4 hospitals the round COMPLETED, and the result matches FedAvg (max |diff|
  1.49e-8). `weights_sha256` is set.
- With 2 hospitals the start is refused with 409: "Secure aggregation needs at least 3 online hospitals
  (with two, each could subtract its own update...)".
- If a node drops during a secure round, the round FAILED: "needs an update from every selected hospital,
  and hospital_d did not send one".

**Tampered updates**, all rejected with a clear reason:

| Update | Reason given |
| --- | --- |
| NaN values | contains NaN or infinite values |
| Wrong shape | Incompatible architecture |
| Wrong signature | declared a different model architecture |
| Pickled garbage | not a valid weights archive |
| Too large | update is 133442 bytes; the limit is 1000 |

After 3 rejections the round fails: "Only 0 valid update(s)".

**Round controls**

- "Aggregate now" with 2 of 4 updates, then "Finalize", COMPLETED.
- "Cancel" FAILED the round with "Cancelled by coordinator@…".
- All three are audited with the actor.
- Aggregating a cancelled round gives 409; a viewer trying to cancel gets 403.

**DP-SGD live** (diabetes, σ 1.1, max ε 10)

- After the first round: A ε 4.69, B 5.13.
- Round 7: C and D declined with "privacy budget exhausted". The hospital page shows "ε 8.91 of 10 (δ
  0.00001) No budget for another round" and the reason.
- Round 8: B declined and the round FAILED (see O2).

**External mode** (`HOSPITAL_NODES=external`, 4 `run_hospital_node.py` processes)

- Diabetes r1 0.668 / 0.000 and secure r2 0.684 / 0.090, identical to in-process.
- With D killed and a 20 s deadline: COMPLETED, with D marked DROPPED.
- A secure round with A, B and C only: COMPLETED.

**Agent** (from source, against the external-mode API)

- Registration → admin approval → node token.
- Rounds with the agent's hospital EVALUATED:

  | Round | Acc / F1 |
  | --- | --- |
  | ehr-r0002 | 0.834 / 0.050 |
  | ecg-r0002 | 0.821 / 0.442 |
  | xray-r0002 | 0.600 / 0.000 |
  | diabetes-r0006 | 0.727 / 0.579 |

- Predict:
  - EHR: 5 patients;
  - ECG: 6 beats labelled;
  - X-ray: Grad-CAM at `features[3]`, aligned with the image by construction (the image is resized, not
    cropped).
- Evaluate (diabetes, n 50): accuracy 0.66, macro-F1 0.616.
- Import of an export with different headings passed the check.

**Revocation**

- After a new token is issued, the old one gives 403.
- After the admin revokes the registration:
  - every node endpoint goes from 200 to 403;
  - the operator's sign-in and existing session give 401;
  - the revoke is audited.

## 6. Endpoint table

Called through the app (TestClient, temporary database) as every role, with no token and with bad input. The node endpoints were called with no token, a wrong token, another hospital's token and a valid token. Also in `final_check/endpoints.md`.

| Endpoint | Rule | Roles tested | Result |
| --- | --- | --- | --- |
| `GET /api/alerts` | alerts_read | allowed admin/coordinator/health_officer: [200]; others: [403]; no token 401 | PASS |
| `POST /api/alerts/{alert_id}/acknowledge` | alerts_manage | allowed admin/health_officer: [200, 409]; others: [403]; no token 401 | PASS |
| `POST /api/alerts/{alert_id}/outcome` | alerts_manage | allowed admin/health_officer: [422]; others: [403]; no token 401 (bad input 422) | PASS |
| `GET /api/analytics/explainability` | explainability_read | allowed admin/coordinator/hospital/hospital_manager/researcher/viewer: [200]; others: [403]; no token 401 (bad input 404) | PASS (note: an unknown modality is 404 Not Found rather than 422) |
| `GET /api/analytics/forecast` | surveillance_read | allowed admin/coordinator/health_officer/hospital/hospital_manager/researcher/viewer: [200]; others: -; no token 401 (bad input 422) | PASS |
| `GET /api/analytics/hotspots` | surveillance_read | allowed admin/coordinator/health_officer/hospital/hospital_manager/researcher/viewer: [200]; others: -; no token 401 (bad input 422) | PASS |
| `GET /api/analytics/options` | surveillance_read | allowed admin/coordinator/health_officer/hospital/hospital_manager/researcher/viewer: [200]; others: -; no token 401 | PASS |
| `GET /api/analytics/overview` | dashboard_overview | allowed admin/coordinator/hospital/hospital_manager/researcher/viewer: [200]; others: [403]; no token 401 | PASS |
| `GET /api/analytics/privacy` | explainability_read | allowed admin/coordinator/hospital/hospital_manager/researcher/viewer: [200]; others: [403]; no token 401 | PASS |
| `GET /api/audit` | audit_read | allowed admin/coordinator: [200]; others: [403]; no token 401 (bad input 422) | PASS |
| `GET /api/audit/verify` | audit_read | allowed admin/coordinator: [200]; others: [403]; no token 401 | PASS |
| `POST /api/auth/demo-login` | public-or-node | anyone: 200 (bad input 422) | PASS |
| `GET /api/auth/me` | any-user | allowed admin/coordinator/health_officer/hospital/hospital_manager/researcher/viewer: [200]; others: -; no token 401 | PASS |
| `POST /api/auth/register` | public-or-node | anyone: 200 (bad input 422) | PASS |
| `POST /api/auth/session` | any-user | allowed admin/coordinator/health_officer/hospital/hospital_manager/researcher/viewer: [200]; others: -; no token 401 | PASS |
| `POST /api/federated/node/data-check` | X-Hospital-Token | no token 403, wrong 403, hospital_b's token for hospital_a 403, valid 409 (bad input 422) | PASS |
| `POST /api/federated/node/heartbeat` | X-Hospital-Token | no token 403, wrong 403, hospital_b's token for hospital_a 403, valid 200 (bad input 422) | PASS |
| `GET /api/federated/node/profile` | X-Hospital-Token | no token 403, wrong 403, hospital_b's token for hospital_a 403, valid 200 | PASS |
| `GET /api/federated/node/rounds` | X-Hospital-Token | no token 403, wrong 403, hospital_b's token for hospital_a 403, valid 200 | PASS |
| `GET /api/federated/node/whoami` | X-Hospital-Token | no token 403, wrong 403, hospital_b's token for hospital_a 403, valid 403 | PASS |
| `GET /api/federated/rounds` | rounds_read | allowed admin/coordinator/hospital/hospital_manager/researcher/viewer: [200]; others: [403]; no token 401 | PASS |
| `POST /api/federated/rounds/start` | admin+coordinator | allowed admin/coordinator: [201, 409]; others: [403]; no token 401 (bad input 422) | PASS |
| `GET /api/federated/rounds/{round_id}` | rounds_read | allowed admin/coordinator/hospital/hospital_manager/researcher/viewer: [200]; others: [403]; no token 401 | PASS |
| `POST /api/federated/rounds/{round_id}/aggregate` | admin+coordinator | allowed admin/coordinator: [409]; others: [403]; no token 401 | PASS |
| `POST /api/federated/rounds/{round_id}/cancel` | admin+coordinator | allowed admin/coordinator: [200]; others: [403]; no token 401 | PASS |
| `POST /api/federated/rounds/{round_id}/evaluations` | X-Hospital-Token | no token 403, wrong 403, hospital_b's token for hospital_a 403, valid 409 (bad input 422) | PASS |
| `POST /api/federated/rounds/{round_id}/failures` | X-Hospital-Token | no token 403, wrong 403, hospital_b's token for hospital_a 403, valid 204 (bad input 422) | PASS |
| `POST /api/federated/rounds/{round_id}/finalize` | admin+coordinator | allowed admin/coordinator: [422]; others: [403]; no token 401 | PASS |
| `GET /api/federated/rounds/{round_id}/global-model` | X-Hospital-Token | no token 403, wrong 403, hospital_b's token for hospital_a 403, valid 409 | PASS |
| `GET /api/federated/rounds/{round_id}/metrics` | rounds_read | allowed admin/coordinator/hospital/hospital_manager/researcher/viewer: [200]; others: [403]; no token 401 | PASS |
| `GET /api/federated/rounds/{round_id}/node-status` | X-Hospital-Token | no token 403, wrong 403, hospital_b's token for hospital_a 403, valid 200 | PASS |
| `POST /api/federated/rounds/{round_id}/participate` | X-Hospital-Token | no token 403, wrong 403, hospital_b's token for hospital_a 403, valid 409 (bad input 422) | PASS |
| `POST /api/federated/rounds/{round_id}/secagg-key` | X-Hospital-Token | re-checked by hand with a valid X25519 key: no token 403, wrong 403, hospital_b's token for hospital_a 403, valid token on a finished round 409; a malformed key gives 422 before the token is checked | PASS (the first automatic run sent a malformed key) |
| `GET /api/federated/rounds/{round_id}/secagg-keys` | X-Hospital-Token | no token 403, wrong 403, hospital_b's token for hospital_a 403, valid 409 | PASS |
| `POST /api/federated/rounds/{round_id}/updates` | X-Hospital-Token | no token 403, wrong 403, hospital_b's token for hospital_a 403, valid 409 (bad input 422) | PASS |
| `GET /api/health` | public-or-node | anyone: 200 | PASS |
| `GET /api/hospitals` | hospitals_list | allowed admin/coordinator/hospital/hospital_manager/researcher/viewer: [200]; others: [403]; no token 401 | PASS |
| `GET /api/hospitals/{hospital_id}` | hospital_detail | allowed admin/coordinator/hospital/hospital_manager/viewer: [200]; others: [403]; no token 401 | PASS |
| `POST /api/hospitals/{hospital_id}/availability` | hospital_availability | allowed admin/coordinator: [200]; others: [403]; no token 401 (bad input 422) | PASS |
| `GET /api/hospitals/{hospital_id}/metrics` | hospital_detail | allowed admin/coordinator/hospital/hospital_manager/viewer: [200]; others: [403]; no token 401 | PASS |
| `POST /api/hospitals/{hospital_id}/participation` | hospital_participation | allowed admin/coordinator/hospital: [200]; others: [403]; no token 401 (bad input 422) | PASS |
| `GET /api/models` | models_read | allowed admin/coordinator/hospital/hospital_manager/researcher/viewer: [200]; others: [403]; no token 401 | PASS |
| `GET /api/models/{model_id}` | models_read | allowed admin/coordinator/hospital/hospital_manager/researcher/viewer: [200]; others: [403]; no token 401 | PASS |
| `GET /api/models/{model_id}/metrics` | models_read | allowed admin/coordinator/hospital/hospital_manager/researcher/viewer: [200]; others: [403]; no token 401 | PASS |
| `GET /api/my-hospital` | any-user | allowed hospital/hospital_manager: [200]; others: [403]; no token 401 | PASS |
| `GET /api/my-hospital/data-template.zip` | any-user | allowed hospital/hospital_manager: [200]; others: [403]; no token 401 | PASS |
| `POST /api/my-hospital/node-token` | node_token_issue | allowed hospital/hospital_manager: [403, 409]; others: [403]; no token 401; a registered hospital's operator got 200 and a working token (Step 7) | PASS (403 for manager_a is correct: it manages built-in hospital_a, and built-in hospitals cannot have tokens issued) |
| `GET /api/officer/forecast-status` | situation_report | allowed admin/coordinator/health_officer: [200]; others: [403]; no token 401 | PASS |
| `GET /api/officer/situation` | situation_report | allowed admin/coordinator/health_officer: [200]; others: [403]; no token 401 | PASS |
| `GET /api/officer/situation.csv` | situation_report | allowed admin/coordinator/health_officer: [200]; others: [403]; no token 401 | PASS |
| `GET /api/officer/situation.pdf` | situation_report | allowed admin/coordinator/health_officer: [200]; others: [403]; no token 401 | PASS |
| `GET /api/planning` | planning_read | allowed admin/hospital_manager: [200, 422]; others: [403]; no token 401 (bad input 422) | PASS |
| `GET /api/planning/assumptions` | planning_read | allowed admin/hospital_manager: [200]; others: [403]; no token 401 | PASS |
| `POST /api/planning/assumptions/{disease}` | assumptions_write | allowed admin: [200]; others: [403]; no token 401 (bad input 422) | PASS |
| `POST /api/planning/capacity` | capacity_write | allowed hospital_manager: [200]; others: [403]; no token 401 (bad input 422) | PASS |
| `GET /api/planning/capacity/history` | planning_read | allowed admin/hospital_manager: [200, 422]; others: [403]; no token 401 | PASS |
| `GET /api/privacy/budget` | privacy_budget_read | allowed admin/coordinator/hospital/hospital_manager/viewer: [200]; others: [403]; no token 401 | PASS |
| `GET /api/registrations` | registrations_manage | allowed admin: [200]; others: [403]; no token 401 | PASS |
| `POST /api/registrations` | public-or-node | anyone: 201 (bad input 422) | PASS |
| `GET /api/registrations/pending-count` | registrations_manage | allowed admin: [200]; others: [403]; no token 401 | PASS |
| `GET /api/registrations/regions` | public-or-node | anyone: 200 | PASS |
| `POST /api/registrations/{registration_id}/approve` | registrations_manage | allowed admin: [200]; others: [403]; no token 401 | PASS |
| `POST /api/registrations/{registration_id}/reject` | registrations_manage | allowed admin: [409]; others: [403]; no token 401 (bad input 422) | PASS |
| `POST /api/registrations/{registration_id}/revoke` | registrations_manage | allowed admin: [200]; others: [403]; no token 401 (bad input 422) | PASS |
| `GET /api/system/config` | public-or-node | anyone: 200 | PASS |
| `GET /api/users` | admin | allowed admin: [200]; others: [403]; no token 401 | PASS |
| `POST /api/users/{user_id}/role` | admin | allowed admin: [409]; others: [403]; no token 401 (bad input 422) | PASS |
| `GET /api/vaccine/plan` | vaccine_read | allowed admin/coordinator: [200]; others: [403]; no token 401 (bad input 422) | PASS |
| `GET /api/vaccine/settings` | vaccine_read | allowed admin/coordinator: [200]; others: [403]; no token 401 | PASS |
| `POST /api/vaccine/settings` | vaccine_settings_write | allowed admin: [200]; others: [403]; no token 401 (bad input 422) | PASS |

Revoked token: registered hospital hospital_revoked_check: token works 200; after a new token is issued the old one gives 403

Revoked registration (a probe script, not in the repo): before the admin revokes the registered hospital, whoami/profile/rounds/heartbeat give 200/200/200/200 with its token; after `POST /api/registrations/{id}/revoke` they give 403/403/403/403, the operator's sign-in gives 401 and the operator's existing session gives 401 on `/api/auth/me`. Audited as HOSPITAL_REGISTRATION_REVOKED.

Server errors (5xx): none

Notes:
- 70 endpoints, listed from the app's OpenAPI schema. Each was called as every role, with no token, and with bad input where it takes input.
- Hospital-node endpoints answer a missing token with 403, not 401 (documented as "403 ... node token is not allowed" in docs/api.md).
- `permissions.py` and `docs/permissions.md` agree (`backend/tests/test_permissions.py` enforces it). `docs/api.md` was missing six endpoints; added in cb049b9.

## 7. Reproducibility

### 7.1 Re-runs against the documented numbers

| Experiment | Documented (`experiments/RESULTS.md`) | Re-run | Environment | Verdict |
| --- | --- | --- | --- | --- |
| PIMA ROC-AUC, TabNet local / FedAvg / centralised | 0.767 / 0.754 / 0.804 | 0.767 / 0.754 / 0.804; every seed identical | pinned `.venv`: torch 2.15.0, scikit-learn 1.9.1, numpy 2.5.4 | Reproduced |
| same | same | 0.780 / 0.738 / 0.781 | torch 2.16.0, scikit-learn 1.10.0, numpy 2.5.5 | Differs: version drift (O3) |
| PIMA ROC-AUC, LR local / FedAvg / centralised | 0.814 / 0.778 / 0.808 | 0.814 / 0.778 / 0.808 | both environments | Reproduced |
| Forecasting, ensemble: MAE / RMSE / 80% coverage / MAE ratio / median ratio / series beaten | 14.52 / 24.85 / 0.736 / 0.792 / 0.798 / 24 of 26 | 14.52 / 24.85 / 0.736 / 0.792 / 0.798 / 24 of 26 | torch 2.16.0, 4 threads | Reproduced |
| Forecasting, MAE ratio: ARIMA(2,1,1) / LSTM | 0.895 / 0.837 | 0.895 / 0.837 | same | Reproduced |
| Forecasting, every other model's row | see the table in RESULTS.md | identical | same | Reproduced, except Prophet's own 80% coverage: 0.575 against 0.581 (its intervals are drawn by random simulation) |
| 2b ECG label skew, FedAvg α = ∞ / 1.0 / 0.1 | 0.834 ± 0.005 / 0.829 ± 0.036 / 0.430 ± 0.079 (3 seeds) | seed 0, after the fix: 0.830 / 0.822 / 0.475 (α = 0.1 with 3 hospitals, as documented: hospital_d sat out). Before the fix: 0.845 / 0.817 | pinned `.venv`, 5 threads, seed 0 | Reproduced. Rounds 1-2 are bit-identical to the producing commit, and each seed-0 value lies in the range its mean ± std allows for one of 3 seeds (0.829-0.839 / 0.787-0.871 / 0.339-0.521). Before the fix, α = ∞ was outside its range. |
| 1e ECG patient-wise, FedAvg | 0.409 ± 0.007 (seed 0 about 0.406: 1f's 0.485 minus the paired Δ +0.079) | seed 0, after the fix: 0.4067 (accuracy 0.885) | same | Reproduced: inside 0.405-0.407, the seed-0 value the rounded documented figures allow |
| 1f ECG patient-wise + RR, FedAvg | 0.477 ± 0.013 (seed 0: 0.485 at round 20 and 0.433 at round 19, known issue 7); paired Δ over 1e +0.079 | seed 0, after both fixes: 0.4855 (round 19: 0.4333; accuracy 0.890). Δ over 1e: 0.4855 − 0.4067 = +0.079. After the first fix only: 0.442 (round 19: 0.458) | same | Reproduced: both documented seed-0 values and the paired Δ match. Rounds 1-2 are bit-identical to `503bc35`, which produced 1f. |
| 1e local / centralised | 0.371 / 0.372 | not re-run (about 1.8 h for 3 seeds × 2 methods); covered by the fix, which applies to every method | | Not re-run |

### 7.2 What was wrong with the ECG experiments, and the fixes

There were two causes, both from `37a878d`. The first affected every ECG experiment except 1f; the second
affected 1f only.

#### The model (F12)


- **Symptom:** at `f7f56b3`, 2b α = ∞, seed 0, FedAvg scored macro-F1 0.845, and α = 1.0 scored 0.817.
  With 3 seeds, a mean of 0.834 and a standard deviation of 0.005, no single seed can be above about
  0.840. The data split was identical to the original (`partitions.csv`), and so was the environment:
  torch 2.15.0+cpu, numpy 2.5.4, Python 3.13.2, 5 threads.
- **Bisection:** the first 2 rounds of α = ∞, seed 0:

  | Commit | Round 1 | Round 2 |
  | --- | --- | --- |
  | `893c2e1` (produced the results) | 0.31842175 | 0.50261019 |
  | `503bc35` (produced 1f) | 0.31842175 | 0.50261019 |
  | `7afe564` | 0.31842175 | 0.50261019 |
  | `37a878d` | 0.36795386 | 0.49456868 |
  | HEAD before the fix | 0.36795386 | 0.49456868 |

- **Cause:** `37a878d` made CNN-BiLSTM+RR the platform's ECG model. The harness uses the platform's model
  unless a config names one, and only 1f named one. So every other ECG experiment trained the RR model,
  fed constant "regular rhythm" inputs on data without RR intervals.
- **Fix:** `f46f016` lets a config name "CNN-BiLSTM" and pins it in the 11 configs that were run with it.
  After the fix, HEAD gives 0.31842175 / 0.50261019 for 2b and 0.35665898 / 0.53660112 for simulated
  ECG 1a, identical to `7afe564`. `a857cdf` adds tests that fail without the fix.
- **Results:** none were committed after `37a878d`, so every documented number was produced with the model
  it describes. No number was changed.

#### The RR clip, 1f only (F13)

- **Symptom:** after the first fix, 1f seed 0 FedAvg still ended at 0.442 (round 19: 0.458). Known issue 7
  in RESULTS.md gives 0.485 (round 19: 0.433).
- **Bisection:** the first 2 rounds of 1f, seed 0, FedAvg:

  | Commit | Round 1 | Round 2 |
  | --- | --- | --- |
  | `503bc35` (produced 1f) | 0.13654241 | 0.35112711 |
  | `7afe564` | 0.13654241 | 0.35112711 |
  | `37a878d` | 0.14654933 | 0.34653055 |
  | `f46f016` (after the first fix) | 0.14654933 | 0.34653055 |
  | `affb3a7` (after this fix) | 0.13654241 | 0.35112711 |

- **Cause:** `37a878d` also made the platform clip RR inputs to 0.2-4.0 times the record's average
  (`RR_RANGE` in `ml/ecg/preprocess.py`), and the experiment goes through the same code. The MIT-BIH data
  has 51 RR values above 4.0, up to 103, in 49 of the 100,666 beats (records 201, 207, 208 and 232), and
  none below 0.2. 1f was run on the raw values.
- **Fix:** `affb3a7`. The 1f config says `rr_clip: false`, and the harness then leaves RR inputs unclipped
  for that run only. The platform keeps its clip, so the deployed model and 1f differ on those 49 beats.
  The new test fails without the fix. After it, the full 20-round seed 0 run ends at 0.4855 (round 19:
  0.4333), as documented.

### 7.3 Docs that no longer match the code

1. **README, "Forecasting" row** (`README.md:30`): it lists naive, seasonal and autoregressive models only.
   The code also has Prophet, statsmodels ARIMA, a global LSTM and their ensemble, which the dashboard uses.
2. **README, "Auth" row** (`README.md:34`): it lists 3 roles. There are 7: admin, coordinator, viewer,
   hospital operator, hospital manager, health officer and researcher (`docs/permissions.md`).
3. **README intro** (`README.md:5`): it says "EHR, ECG and chest X-ray". There is also a diabetes model.
4. **`docs/setup.md:39`**: it says `npm install`. The README (`README.md:49`) correctly says
   `npm install --legacy-peer-deps`, because plain `npm install` trips an npm 10 bug.
5. **RESULTS.md, "Reproduce"**:
   - the command doesn't mention `wfdb`, which `experiments/mitdb.py` needs and which is in no
     requirements file;
   - it doesn't say that PIMA and forecasting have their own entry points (`python -m experiments.pima`,
     `python -m experiments.forecasting experiments/configs/surveillance_forecasting.yaml`); see O13.
6. **`hospital_agent/requirements.txt:2`**: it says "Pinned to the coordinator's versions". The agent pins
   torch 2.15.0 / scikit-learn 1.9.1, but the coordinator requires only `torch>=2.2` /
   `scikit-learn>=1.4`.
7. **`frontend/src/utils/constants.js:146-149`**: the download link is for the agent-v1.1.0 release, and
   the agent is 1.5.0.
8. **`docs/verification.md:54-56`**: it explains the X-ray "No finding" result by random weights and
   64×64 images. The check found that stale eval-mode BatchNorm statistics are the main cause (O1).

## 8. Security findings

| Check | Finding |
| --- | --- |
| Secrets in the repo | None. detect-secrets shows only false positives. `.env` files are git-ignored; `backend/.env` exists locally and is ignored. |
| Secrets in git history | One old Supabase anon key (public by design). You judged it harmless. |
| `allow_pickle` | `False` everywhere outside the tests (F6). Weight archives with pickled data are refused ("not a valid weights archive"). |
| HTTPS | The node and agent refuse plain HTTP beyond loopback and private networks (`ml/training/http_transport.py`), unless `MEDIFED_ALLOW_INSECURE_HTTP=1`. Tailscale's 100.64.0.0/10 counts as non-local, so it needs HTTPS (Funnel provides it). |
| CORS | An explicit list from `CORS_ORIGINS`, with `allow_credentials=False` and only GET / POST. Nothing stops someone setting `CORS_ORIGINS=*`, but auth is a bearer header, not cookies, so the risk is low. |
| Passwords | scrypt |
| Rate limits | Sign-in: 10 failures per 15 minutes per address, then 429; 30 sign-ins per 10 minutes. Registration: 429 after 5. |
| Audit chain | Editing a row is detected: `/api/audit/verify` reports `first_invalid_id`. |
| Node tokens | A missing, wrong, other hospital's, superseded or revoked token gives 403. Revoking also locks out the operator (401). |
| Agent token | Kept in the system credential store; not found in the agent's files or logs or in the API log; `forget_token` removes it. |
| Update validation | NaN, shape, signature, pickled payload and size are all rejected (section 5). |
| Secure aggregation | Matches FedAvg to 1.49e-8. Refused with fewer than 3 hospitals. |
| pip-audit | Pillow 13.0.0, GHSA-rr9w-vmjp-9cg9 (medium, ImageMath, which MediFed doesn't use); no fixed version yet. |
| npm audit | Fixed: vite (critical), axios (moderate), ws (high), in `4583b91`. Left: 2 high in jsdom / parse5, test-only, which need jsdom 29 (a major version). |

## 9. Decisions only you can make

1. **X-ray model (O1).** Options:
   - `XRAY_PRETRAINED=true` (ImageNet weights, a one-time download);
   - recalibrate BatchNorm on local data before evaluating;
   - FedBN (keep BatchNorm local);
   - GroupNorm instead of BatchNorm;
   - leave it as documented.

   Any of the first four changes the model and needs new results. For the viva, avoid an X-ray Grad-CAM
   demo with the seeded model, or explain the empty map.
2. **Pin versions (O3).** Pin `backend/requirements.txt` to the experiment environment (torch 2.15.0,
   torchvision 0.29.2, scikit-learn 1.9.1, numpy 2.5.4) or add a lock file, or state the versions in
   RESULTS.md.
3. **Agent server address and download link (O5).** Replace your Funnel URL with a placeholder or require
   it at first start. Publishing an agent-v1.5.0 release and updating the link is an outward action, so I
   haven't done it.
4. **DP-SGD invitations (O2).** Stop inviting hospitals whose last round was refused for budget, or leave
   it as is and document it.
5. **Isolation Forest threshold (O4).** Raise it above 0.63, or leave it advisory.
6. **The screenshots.** `final_check/screens/` is about 410 PNGs and 120 MB. I recommend not committing
   them; a handful could go in if you want evidence in the repo.
7. **Minor items.**
   - jsdom 29 (O14); a CORS `*` guard; the CSV BOM (O10); the PDF note column (O11);
   - the mobile layout items (O6–O8); the 33 ruff style findings in the two plotting scripts;
   - adding a frontend linter.
8. **Pushing `final-check`, and how to merge it.** Nothing is pushed until you say so.
