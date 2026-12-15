from fastapi.testclient import TestClient
from backend.main import app
from sklearn.datasets import load_iris, load_diabetes

client = TestClient(app)

def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_invalid_upload():
    assert client.post("/datasets", files={"file": ("bad.txt", b"bad")}).status_code == 400

def test_classification():
    df = load_iris(as_frame=True).frame
    result = client.post("/datasets", files={"file": ("iris.csv", df.to_csv(index=False))})
    assert result.status_code == 200
    trained = client.post("/train", json={"dataset_id": result.json()["id"], "target": "target", "task": "classification"})
    assert trained.status_code == 200, trained.text
    model = trained.json()
    assert 0 <= model["test_metrics"]["accuracy"] <= 1
    prediction = client.post("/predict", json={"model_id": model["model_id"], "rows": df.drop(columns="target").head(2).to_dict("records")})
    assert prediction.status_code == 200
    assert len(prediction.json()["predictions"]) == 2

def test_regression():
    df = load_diabetes(as_frame=True).frame
    uploaded = client.post("/datasets", files={"file": ("diabetes.csv", df.to_csv(index=False))}).json()
    response = client.post("/train", json={"dataset_id": uploaded["id"], "target": "target", "task": "regression"})
    assert response.status_code == 200, response.text
    assert response.json()["test_metrics"]["rmse"] >= 0
