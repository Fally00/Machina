# Rayan — Team Leader, API and Integration

**Your job:** the API/backend, plus everything nobody else owns. You are the glue; everyone else plugs into what you set up.

## Tasks

- [ ] `config/settings.py`: label rule (`RUL <= 30`), sensor list, window size, model names, artifact names. **Do this first, it unblocks everyone.**
- [ ] `src/classification/label_generator.py`: remaining life → label
- [ ] `src/data/preprocessing.py` and `feature_engineering.py`: drop constant sensors, rolling mean/std
- [ ] `src/classification/models/__init__.py`: registry that collects the 3 `build_model()` functions
- [ ] `src/classification/train.py`: load → split → train 3 models → evaluate → save models + `metrics.json`
- [ ] `src/classification/predict.py`: load saved model, predict one engine
- [ ] Backend: `backend/` (app, routes, services, schemas), `src/utils/`, `run.py`
- [ ] `frontend/api.js`: the only file that talks to the backend
- [ ] `.gitignore`, `requirements.txt`
- [ ] Review and merge PRs, final report + slides, Monday clean-clone test

## Files you own

```text
config/                         # settings
backend/                        # everything
run.py
frontend/api.js
src/utils/
src/data/preprocessing.py
src/data/feature_engineering.py
src/classification/{label_generator,train,predict}.py
src/classification/models/__init__.py
.gitignore, requirements.txt, docs/
```

## Depends on / hands off to

- Needs Tamim's loader + 4-part split, and the three `build_model()` files.
- Gives everyone `settings.py` (Sat evening) and Abdelrahman the endpoint list.

## Due

- Sat evening: `settings.py`, `label_generator.py`
- Sun noon: `train.py` runs end to end
- Sun night: backend + `api.js` working
- Mon noon: freeze

## If the pile gets too big

Hand `preprocessing.py` + `feature_engineering.py` to Tamim (lightest load).
