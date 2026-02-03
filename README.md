# Diabetes Prediction API

A lightweight **FastAPI** backend that exposes your KNN diabetes-prediction
model over HTTP.  Works on **Python ≥ 3.13**.

---

## Project layout

```
diabetes_backend/
├── main.py           ← FastAPI app, routes, CORS
├── model.py          ← Training data, Pipeline, predict()
├── schemas.py        ← Pydantic input / output models
├── requirements.txt  ← Pinned deps (all 3.13-compatible)
└── README.md         ← this file
```

---

## Quick start

```bash
# 1.  Create & activate a virtual env  (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2.  Install dependencies
pip install -r requirements.txt

# 3.  Launch the server  (auto-reloads on file change)
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The server trains the model automatically on the first start.

---

## Endpoints

| Method | Path        | Description                         |
|--------|-------------|-------------------------------------|
| GET    | `/health`   | Liveness check → `{"status":"ok"}`  |
| POST   | `/predict`  | Run a single prediction             |
| GET    | `/docs`     | Swagger UI (auto-generated)         |
| GET    | `/redoc`    | ReDoc UI (auto-generated)           |

---

## Example request / response

### cURL

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":35,"bmi":30.2,"glucose":110,"blood_pressure":78}'
```

### Response

```json
{
  "diabetic": true,
  "label": "Diabetic",
  "input_received": {
    "age": 35.0,
    "bmi": 30.2,
    "glucose": 110.0,
    "blood_pressure": 78.0
  }
}
```

### Python (requests)

```python
import requests

url = "http://127.0.0.1:8000/predict"
payload = {
    "age": 35,
    "bmi": 30.2,
    "glucose": 110,
    "blood_pressure": 78,
}
resp = requests.post(url, json=payload)
print(resp.json())
```

---

## Input validation rules

| Field            | Min   | Max   |
|------------------|-------|-------|
| age              | 0     | 120   |
| bmi              | 10    | 60    |
| glucose          | 0     | 300   |
| blood_pressure   | 0     | 200   |

Values outside these ranges return a **422 Unprocessable Entity** with
details about which field failed.

---

## Notes

* The training data is hard-coded in `model.py`.  Swap the `DATA` dict
  for `pd.read_csv(...)` or a database query when you move to production.
* `pickle` serialisation is intentionally removed — the model is re-trained
  from the small dataset on every server start, which keeps the code simple
  and avoids pickle-based security risks.  For large datasets, add a
  `joblib.dump / joblib.load` step inside `train_model()`.
* CORS is currently set to `allow_origins=["*"]`.  Restrict this to your
  frontend's origin before deploying.
