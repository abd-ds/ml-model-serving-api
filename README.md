# ML Model Serving API 🚀

Serve a trained machine learning model as a production-style REST API using **FastAPI** and **Docker**.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

## 🎯 Goal

Take a model from a notebook to an API that anyone can call, packaged so it runs the same way on any machine.

## 🗂️ Structure

```
ml-model-serving-api/
├── app/
│   ├── main.py          # FastAPI app and routes
│   ├── schemas.py       # Pydantic request/response models
│   └── model.py         # model loading and prediction
├── training/
│   └── train.py         # trains and saves the model
├── models/              # created by training, not committed
├── tests/               # API tests with pytest
├── Dockerfile
├── requirements.txt
└── README.md
```

## 🛣️ Roadmap

- [x] Train a baseline model (scikit-learn / XGBoost) and save it
- [x] `/predict` endpoint with input validation (Pydantic)
- [x] `/health` endpoint
- [x] Dockerfile and `docker run` instructions
- [x] Unit tests with pytest
- [x] GitHub Actions CI (lint + tests)
- [x] Basic request logging and latency metrics

## ⚡ Quick start

With Docker (the model is trained during the build):

```bash
docker build -t ml-serving-api .
docker run -p 8000:8000 ml-serving-api
```

Or locally, with Python 3.13:

```bash
pip install -r requirements-dev.txt
python -m training.train
uvicorn app.main:app --reload
```

Then open http://localhost:8000/docs, or call the API:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"mean_radius": 17.99, "mean_texture": 10.38, "mean_smoothness": 0.1184, "mean_concavity": 0.3001, "mean_symmetry": 0.2419}'
```

```json
{"label": "malignant", "malignant_probability": 0.9968, "version": "1.0.0"}
```

Run the tests with `pytest`.

## 📊 Model

Logistic regression on five features of scikit-learn's breast cancer dataset, with malignant as the positive class. Scores on the 20% held-out test set:

| Accuracy | F1 | ROC-AUC |
|---|---|---|
| 0.921 | 0.892 | 0.982 |

This is a demo of model serving, not a medical tool.

## 📄 License

MIT
