# Endpoint check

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
