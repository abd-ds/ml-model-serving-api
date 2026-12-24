import pytest
from fastapi.testclient import TestClient

from app.main import app
from training.train import train

MALIGNANT = {
    "mean_radius": 17.99,
    "mean_texture": 10.38,
    "mean_smoothness": 0.1184,
    "mean_concavity": 0.3001,
    "mean_symmetry": 0.2419,
}
BENIGN = {
    "mean_radius": 9.5,
    "mean_texture": 12.4,
    "mean_smoothness": 0.09,
    "mean_concavity": 0.02,
    "mean_symmetry": 0.17,
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("models")
    train(model_dir)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MODEL_DIR", str(model_dir))
        with TestClient(app) as test_client:
            yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "1.0.0"}
    assert "X-Process-Time-Ms" in response.headers


@pytest.mark.parametrize(("sample", "label"), [(MALIGNANT, "malignant"), (BENIGN, "benign")])
def test_predict(client, sample, label):
    response = client.post("/predict", json=sample)
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == label
    assert (body["malignant_probability"] >= 0.5) == (label == "malignant")


@pytest.mark.parametrize(
    "change",
    [{"mean_radius": -1}, {"mean_radius": "large"}, {"mean_radius": None}, {"unknown": 1}],
)
def test_invalid_input_is_rejected(client, change):
    assert client.post("/predict", json=MALIGNANT | change).status_code == 422


def test_missing_field_is_rejected(client):
    sample = {k: v for k, v in MALIGNANT.items() if k != "mean_radius"}
    assert client.post("/predict", json=sample).status_code == 422
