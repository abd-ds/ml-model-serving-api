# ML Model Serving API 🚀

> 🚧 **Work in progress.** This repo is being built step by step. See the roadmap below.

Serve a trained machine learning model as a production-style REST API using **FastAPI** and **Docker**.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

## 🎯 Goal

Take a model from a notebook to an API that anyone can call, packaged so it runs the same way on any machine.

## 🗂️ Planned structure

```
ml-model-serving-api/
├── app/
│   ├── main.py          # FastAPI app and routes
│   ├── schemas.py       # Pydantic request/response models
│   └── model.py         # model loading and prediction
├── training/
│   └── train.py         # trains and saves the model
├── models/              # saved model artifacts (.joblib)
├── tests/               # API tests with pytest
├── Dockerfile
├── requirements.txt
└── README.md
```

## 🛣️ Roadmap

- [ ] Train a baseline model (scikit-learn / XGBoost) and save it
- [ ] `/predict` endpoint with input validation (Pydantic)
- [ ] `/health` endpoint
- [ ] Dockerfile and `docker run` instructions
- [ ] Unit tests with pytest
- [ ] GitHub Actions CI (lint + tests)
- [ ] Basic request logging and latency metrics

## ⚡ Quick start (coming soon)

```bash
docker build -t ml-serving-api .
docker run -p 8000:8000 ml-serving-api
# then open http://localhost:8000/docs
```

## 📄 License

MIT
