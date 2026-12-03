# Vaccine requirement planning

How many vaccine doses each region may need over the next weeks, worked out from the regional case forecasts.
This is a **planning estimate** under stated ratios. It is not an epidemiological model of vaccine demand and not
a prediction of who will be vaccinated.

- **Page:** Vaccine Planning (administrators and FL coordinators).
- **API:** `GET /api/vaccine/plan`, `GET /api/vaccine/settings`, `POST /api/vaccine/settings` (administrators only).
- **Code:** `analytics/vaccine_planning.py` (the arithmetic), `backend/app/analytics/vaccine_service.py` (its
  inputs), `backend/app/routers/vaccine.py`, `frontend/src/pages/VaccinePlanning.jsx`.

## Inputs

Only aggregated data is used. No patient record, image or signal is involved.

- **Forecast:** the stored ensemble forecast per region and disease, i.e. the weekly predicted cases and the 80%
  likely range (see [Forecasting](methodology.md)). The plan is recomputed from the newest stored forecast on every
  request, so it changes as soon as a new forecast run finishes.
- **Observed weekly counts:** the regional totals the hospitals report, with small counts suppressed. These are
  used for the trend.
- **Surveillance z-score:** the anomaly score of the latest week, as used for hotspot detection. It feeds the
  priority.

## The arithmetic

For each region and disease, over the next `weeks` forecast weeks (default 4, between 1 and 12):

| Quantity | Formula |
|---|---|
| Estimated susceptible | forecasted cases × people at risk per case (`case_to_susceptible`) |
| Doses needed | estimated susceptible × `coverage_target` × `doses_per_person` × `wastage_factor` |
| Buffer stock | (doses needed over the horizon ÷ weeks) × `buffer_stock_weeks` |
| Total requirement | doses needed + buffer stock |

- **Weekly buffer:** each week carries its share of the buffer (that week's doses × buffer weeks ÷ weeks), so the
  weekly figures add up to the horizon's buffer.
- **Low and high values:** the same arithmetic on the lower and upper ends of the forecast's 80% range.
- **Negative forecasts:** a forecast below zero counts as zero cases.

**Worked example.** Take 100 forecast cases a week for 4 weeks, 10 people at risk per case, and the defaults
(80% coverage, 2 doses, 1.10 wastage, 2 buffer weeks):
- doses needed per week = 100 × 10 × 0.8 × 2 × 1.1 = **1,760**, and 7,040 over the 4 weeks;
- buffer = 7,040 ÷ 4 × 2 = **3,520**;
- total requirement = **10,560** doses.

## Priority

```
priority = 100 × (0.6 × min(max(z, 0), 4) / 4  +  0.4 × min(max(trend, 0), 1))
```

- `z` is the surveillance z-score of the latest week. A suppressed or incomplete week counts as 0.
- `trend` is the relative change of the mean forecast over the horizon against the mean of the last 4 observed
  weeks.
- A falling or flat forecast adds nothing, and both parts are capped, so the score stays between 0 and 100.
- The table and the chart are ranked by priority, then by total requirement.

## Parameters

| Parameter | Default | Range |
|---|---|---|
| `coverage_target` | 0.80 | (0, 1] |
| `doses_per_person` | 2 | (0, 10] |
| `wastage_factor` | 1.10 | [1, 3] |
| `buffer_stock_weeks` | 2 | [0, 52] |
| `case_to_susceptible` (influenza-like illness / dengue / acute gastroenteritis) | 10 / 8 / 5 | (0, 10,000] |

- **Assumed values:** the people-at-risk ratios are placeholders. The page labels them "Assumed values, replace
  with local figures" until an administrator saves their own.
- **Audit:** every change is written to the audit log (`VACCINE_SETTINGS_CHANGED`) with the old and new values.

## API

- `GET /api/vaccine/plan?disease=<id>&region=<id or name>&weeks=<1-12>` returns:
  - `items`: one per region and disease, with the weekly rows, totals, `z_score`, `trend`, `priority_score` and
    `rank`;
  - `regions`: totals per region, by disease;
  - `totals` and `highest_priority`;
  - `missing`: region–disease pairs with no forecast, and why;
  - `forecast`: the run used and its data date.
  - Without a stored forecast it returns `available: false` and a reason.
- `GET /api/vaccine/settings` returns the parameters in use (administrators and FL coordinators).
- `POST /api/vaccine/settings` changes any of them (administrators only). Fields left out keep their value.

## Limits

- **Assumed ratios:** the result is only as good as the people-at-risk ratio and the coverage target. Both are
  assumptions until a public-health team sets them.
- **Forecast quality:** the forecasts are statistical projections with their own error. In the demo the weekly
  counts are **SIMULATED**, so the doses shown are illustrative.
- **Not modelled:** a vaccine's effectiveness, existing immunity, age groups and supply lead times.
