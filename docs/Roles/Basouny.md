# Basouny — Frontend Support (styling and charts)

**Your job:** make Abdelrahman's page look good and draw the charts. **You do not touch the API** (`api.js` and `backend/` are Rayan's).

## Tasks

- [ ] `style.css`: one file for the whole look, dark and clean, readable tables, cards, tabs, buttons
- [ ] Make it work on a phone-width screen (one section in `style.css`, no separate file)
- [ ] `charts.js` with these functions, each taking a plain JS object and drawing with Plotly:
  - `drawRoc(data)`: one ROC curve per model + the diagonal chance line, AUC in the legend
  - `drawTrajectory(data)`: risk probability over an engine's life, marker at the current cycle
  - `drawSensitivity(data)`: grouped bars, one group per label rule (RUL ≤ 20 / 30 / 50)
  - `drawImportance(data)`: horizontal bars for the top features
- [ ] Test every chart with fake data first, so you never wait for the backend

## Files you own

```text
frontend/style.css
frontend/charts.js
```

## Rules

- **Never fetch data inside `charts.js`.** Abdelrahman passes the data in.
- **Never edit `api.js` or anything in `backend/`.** If you need the data in a different shape, ask Rayan.
- Container ids come from Abdelrahman: `roc`, `trajectory`, `sensitivity`, `importance`.

## Depends on / hands off to

- Needs: the container ids from Abdelrahman.
- Gives: a finished look and working charts.

## Due

- Sat night: `style.css` first version, `drawRoc` with fake data
- Sun 14:00: all 4 charts
- Sun night: phone check
