# Abdelrahman — Frontend

**Your job:** one simple page with three tabs. We cut the frontend from 13 files to 5 on purpose, so it stays fast to build and easy to finish.

## What the page is

| Tab | Shows |
|---|---|
| Dashboard | 4 summary cards + a results table (model, AUC, accuracy, precision, recall, F1) |
| Predict | pick a model and an engine, a slider for engine age, the verdict (Normal / Approaching Maintenance) and a risk bar |
| Compare | metrics table, plus 4 chart boxes that Basouny's `charts.js` fills |

## Tasks

- [ ] `index.html`: the page with the 3 tabs and these chart container ids: `roc`, `trajectory`, `sensitivity`, `importance`
- [ ] `app.js`: tab switching, filling cards and tables, wiring the controls
- [ ] Call the API **only** through the functions in Rayan's `api.js`
- [ ] Pass the data to Basouny's `drawRoc / drawTrajectory / drawSensitivity / drawImportance`
- [ ] Show a clear message when the API returns an error or the models are not trained yet
- [ ] Start with **fake data** hard-coded in `app.js`, swap to the real API on Sunday

## Files you own

```text
frontend/index.html
frontend/app.js
```

## Rules to keep it small

- One page, no templates, no extra pages, no about page (3 lines in the footer is enough).
- No frameworks. Plain HTML + JS. Plotly is loaded from a CDN in `index.html`.
- If a feature costs more than an hour, cut it.

## Depends on / hands off to

- Needs: Rayan's `api.js` function names, Basouny's chart function names (in `TEAM_ROLES.md`).
- Gives: the final demo.

## Due

- Sat night: page skeleton with fake data
- Sun night: wired to the real API
- Mon morning: bug fixes only
