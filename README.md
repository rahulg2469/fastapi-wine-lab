# FastAPI Lab: Wine Classifier API

A production-style REST API that serves a scikit-learn model with **FastAPI**.
This is my modified version of [Lab 1 of the FastAPI series](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs)
from the MLOps course. The original served a Decision Tree trained on Iris. This version reworks the
**API layer** (the lab's core concept) and also switches the dataset and model.

See [What I changed](#5-what-i-changed) for the full list.

---

## 1. Prerequisites

You need two things installed: **Python** and **Git**.

| Tool | Version | Check with | Install from |
|---|---|---|---|
| Python | **3.11** recommended (3.10 – 3.12 work; tested on 3.11.0) | `python --version` | https://www.python.org/downloads/ |
| Git | any recent version | `git --version` | https://git-scm.com/downloads |

**Windows:** in the Python installer, tick **"Add python.exe to PATH"**. Installing Git also gives you
**Git Bash**, which can run every command in this README exactly as written.

**Mac/Linux:** use `python3` wherever this README says `python`, if `python` isn't found.

> Python 3.13+ is **not** supported, because the pinned `numpy==1.26.4` has no wheels for it.

---

## 2. Setup

### 2.1 Clone the repo

```bash
git clone https://github.com/<rahulg2469>/fastapi-wine-lab.git
cd fastapi-wine-lab
```

### 2.2 Create and activate a virtual environment

```bash
python -m venv .venv
```

Activate it (pick your terminal):

| Terminal | Command |
|---|---|
| Git Bash (Windows) | `source .venv/Scripts/activate` |
| PowerShell (Windows) | `.venv\Scripts\Activate.ps1` |
| Command Prompt (Windows) | `.venv\Scripts\activate.bat` |
| Mac / Linux | `source .venv/bin/activate` |

Your prompt should now start with `(.venv)`.

### 2.3 Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

All versions are pinned in `requirements.txt`:

| Package | Version | Purpose |
|---|---|---|
| fastapi | 0.115.6 | web framework |
| uvicorn | 0.32.1 | ASGI server that runs the app |
| pydantic | 2.10.4 | request/response validation |
| scikit-learn | 1.5.2 | model training |
| numpy | 1.26.4 | arrays |
| joblib | 1.4.2 | saving/loading the model |
| pytest | 8.3.4 | tests |
| httpx | 0.27.2 | required by FastAPI's TestClient |

---

## 3. Run it

> **Run every command from the project root** (the folder containing `README.md`), with the venv activated.

### 3.1 Train the model

```bash
python -m src.train
```

**Success looks like:**

```
CV accuracy:   0.9862 (+/- 0.0276)
Test accuracy: 1.0000
Top features:  ['color_intensity', 'flavanoids', 'proline']
Model saved to   .../model/wine_model.pkl
Metrics saved to .../model/metrics.json
```

### 3.2 Start the API server

```bash
uvicorn src.main:app --reload
```

**Success looks like:**

```
INFO wine_api: Model loaded from ...\model\wine_model.pkl
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

Leave this running. Every request is logged in this window.

### 3.3 Try the API

**Easiest (any OS):** open **http://127.0.0.1:8000/docs** in a browser. This is the interactive
Swagger UI. Click an endpoint → **Try it out** → **Execute**. `/predict` comes pre-filled with a
real wine sample.

**From a terminal** (open a second terminal; Git Bash, Mac or Linux):

Health check:

```bash
curl -i http://127.0.0.1:8000/health
```

```
HTTP/1.1 200 OK
x-process-time: 1.68ms
{"status":"ok","model_loaded":true}
```

Single prediction:

```bash
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"alcohol":14.23,"malic_acid":1.71,"ash":2.43,"alcalinity_of_ash":15.6,"magnesium":127,"total_phenols":2.8,"flavanoids":3.06,"nonflavanoid_phenols":0.28,"proanthocyanins":2.29,"color_intensity":5.64,"hue":1.04,"od280_od315_of_diluted_wines":3.92,"proline":1065}'
```

```json
{"class_id":0,"class_name":"class_0","confidence":1.0,
 "probabilities":{"class_0":1.0,"class_1":0.0,"class_2":0.0},"warnings":[]}
```

Invalid input (negative alcohol + an unknown field) is rejected with **422** and a clear reason:

```bash
curl -s -i -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"alcohol":-5,"malic_acid":1.71,"ash":2.43,"alcalinity_of_ash":15.6,"magnesium":127,"total_phenols":2.8,"flavanoids":3.06,"nonflavanoid_phenols":0.28,"proanthocyanins":2.29,"color_intensity":5.64,"hue":1.04,"od280_od315_of_diluted_wines":3.92,"proline":1065,"price":20}'
```

```
HTTP/1.1 422 Unprocessable Entity
{"detail":[{"type":"greater_than","loc":["body","alcohol"],"msg":"Input should be greater than 0",...},
           {"type":"extra_forbidden","loc":["body","price"],"msg":"Extra inputs are not permitted",...}]}
```

Model info:

```bash
curl -s http://127.0.0.1:8000/model/info
```

```json
{"model_type":"StandardScaler + RandomForestClassifier","n_estimators":200,
 "cv_accuracy_mean":0.9862,"test_accuracy":1.0,"n_train":142,"n_test":36,
 "features":[...13 features...],"classes":["class_0","class_1","class_2"],
 "top_features":[{"feature":"color_intensity","importance":0.1874}, ...]}
```

> **PowerShell users:** `curl` there is an alias for a different command and the quoting differs.
> Use the `/docs` page instead, or run these commands in Git Bash.

Stop the server with `Ctrl+C`.

### 3.4 Run the tests

No server needs to be running:

```bash
pytest -v
```

**Success looks like:**

```
tests/test_api.py::test_root PASSED
tests/test_api.py::test_health_ok PASSED
...
tests/test_api.py::test_process_time_header PASSED
======================== 22 passed in 2.04s ========================
```

---

## 4. API reference

| Method | Path | Description | Success | Errors |
|---|---|---|---|---|
| GET | `/` | Welcome + links | 200 | |
| GET | `/health` | Is the model loaded? | 200 | 503 if no model |
| GET | `/model/info` | Model type, scores, features, classes, top features | 200 | 503 |
| POST | `/predict` | Classify one wine | 200 | 422 invalid input, 503 |
| POST | `/predict/batch` | Classify 1–100 wines: `{"samples": [ ... ]}` | 200 | 422, 503 |

**Input:** 13 numeric features. `od280/od315_of_diluted_wines` from the dataset is exposed as
`od280_od315_of_diluted_wines`, because `/` isn't valid in a field name.

**Prediction output:** `class_id`, `class_name`, `confidence` (highest probability),
`probabilities` (per class) and `warnings` (features outside the training range).

---

## 5. What I changed

Git history shows each step: the first commit is the untouched original lab, and each later
commit is one group of changes (`git log --oneline`).

### 5.1 API layer (`src/main.py`, `src/predict.py`), the core of the lab

| Change | Original | Now | Why it matters |
|---|---|---|---|
| **Model loading** | Re-read the `.pkl` from disk on **every request** | Loaded **once at startup** with FastAPI's `lifespan` handler | Removes disk I/O per request; the standard way to serve models |
| **Endpoint style** | `async def` calling blocking model code | Plain `def` endpoints | FastAPI runs `def` endpoints in a thread pool, so CPU-bound inference doesn't block the event loop |
| **Input validation** | Types only (`float`) | Every feature has `Field` min/max bounds; unknown fields are rejected (`extra="forbid"`) | Bad input gets a precise **422** instead of a nonsense prediction |
| **Out-of-range warnings** | None | Values that pass validation but are outside the **training data's** min/max return a warning | Tells the caller when the model is extrapolating (confidence visibly drops) |
| **Response** | Bare integer (`0`, `1`, `2`) | `class_name`, `confidence`, per-class `probabilities`, `warnings` | Usable by clients without knowing the label encoding |
| **Batch endpoint** | None | `POST /predict/batch` (1–100 samples, one vectorized model call) | Fewer HTTP round trips for many predictions |
| **Health check** | `GET /` always returned "healthy" | `GET /health` checks the model is actually loaded; **503** if not | Usable as a real readiness probe |
| **Model info** | None | `GET /model/info` returns model type, CV/test accuracy, features, classes, top-5 feature importances | Lets clients and operators see what's deployed |
| **Missing model** | Server crashed on the first request | Server still starts; `/health` and predictions return a clear **503** "run training" message | Fails loudly and helpfully |
| **Error handling** | `except Exception` → 500 with `str(e)` leaked to the client | Client errors → 422; unexpected errors → generic 500, full traceback **logged** server-side | Doesn't leak internals |
| **Logging & timing** | None | Middleware logs method, path, status and duration, and adds an `X-Process-Time` header | Basic observability |
| **Docs** | Empty request body in `/docs` | Real example wine pre-filled; API title, description, version | Easier to try out |
| **Paths** | Relative (`../model/...`), only worked from inside `src/` | Absolute, built from `Path(__file__)` | Runs from anywhere |
| **Run command** | Original README said `uvicorn app:main` (no `app.py` exists) | `uvicorn src.main:app` | Actually works |

### 5.2 Data and model (`src/data.py`, `src/train.py`)

- **Dataset:** Iris → **Wine** (`sklearn.datasets.load_wine`, 178 samples, 13 features, 3 classes;
  built into scikit-learn, no download). Stratified 80/20 train/test split.
- **Model:** depth-3 `DecisionTreeClassifier` → a `Pipeline` of `StandardScaler` +
  `RandomForestClassifier(n_estimators=200)`. Scaling is saved inside the pipeline, so the API can't
  forget it.
- **Evaluation:** the original never used its test split. Training now reports 5-fold CV accuracy
  and held-out test accuracy.
- **`model/metrics.json`:** accuracy, per-class classification report, feature importances and
  per-feature training ranges. The API reads this for `/model/info` and the range warnings.

### 5.3 Tests (`tests/test_api.py`), new

22 pytest tests using FastAPI's `TestClient`: health (including the 503 case), one real sample per
class, missing/extra/invalid fields, exact boundary values, range warnings, batch size limits,
model info, a minimum-accuracy check (≥ 0.90), and the timing header.

### 5.4 Reproducibility

- All dependencies pinned; Python version stated.
- `pytest.ini` so plain `pytest` works from the project root.
- `.gitignore` for the venv and caches.

---

## 6. Project structure

```
fastapi-wine-lab/
├── model/
│   ├── wine_model.pkl      # trained pipeline (created by training)
│   └── metrics.json        # scores, report, feature info (created by training)
├── src/
│   ├── __init__.py
│   ├── data.py             # load Wine + stratified split
│   ├── train.py            # train, evaluate, save model + metrics
│   ├── predict.py          # WineModel: load once, predict with probabilities
│   └── main.py             # FastAPI app: schemas, endpoints, middleware, errors
├── tests/
│   └── test_api.py         # 22 API tests
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `python: command not found` | Mac/Linux: use `python3`. Windows: reinstall Python with "Add to PATH" ticked, or try `py`. |
| `ModuleNotFoundError: No module named 'src'` | You're not in the project root. `cd` to the folder containing `README.md`. Use `python -m src.train`, not `python src/train.py`. |
| `ModuleNotFoundError: fastapi` (or similar) | The venv isn't activated (no `(.venv)` in the prompt). Activate it (section 2.2). |
| PowerShell: "running scripts is disabled" | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again. |
| `/health` returns 503 / "Model not loaded" | Run `python -m src.train`, then restart the server. |
| `[Errno 10048]` / "address already in use" | Another server is on port 8000. Stop it, or use `uvicorn src.main:app --port 8001`. |
| `pip install` fails building numpy | You're probably on Python 3.13+. Install Python 3.11 and recreate the venv. |
