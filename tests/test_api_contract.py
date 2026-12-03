"""Pruebas del contrato de la API VisIA y persistencia SQLite (Entrega 2, Reto IMACASA — PC12).

19 pruebas ejecutadas contra el modelo ONNX real y las imágenes de pruebas/:
- 1 prueba de GET /health público
- 3 pruebas de GET /info (sin auth, auth inválida, auth válida)
- 4 pruebas de errores en POST /predict (sin auth, auth inválida, vacío, corrupto)
- 6 pruebas parametrizadas de contrato sobre las 6 imágenes de pruebas/
- 2 pruebas de regresión con resultado conocido (IMG_2754 -> DEFECTO; IMG_5316 -> OK)
- 3 pruebas de historial persistente en SQLite (GET /history, PATCH /history/{id}/qa, DELETE /history)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PRUEBAS_DIR = ROOT / "pruebas"

SAMPLES = [
    "IMG_2255.HEIC",
    "IMG_2282.HEIC",
    "IMG_2677.jpeg",
    "IMG_2754.jpeg",
    "IMG_2870.jpeg",
    "IMG_5316.HEIC",
]

AUTH_USER = os.environ.get("AUTH_USER", "imacasa")
AUTH_PASS = os.environ.get("AUTH_PASS", "Camisas2026")
VALID_AUTH = (AUTH_USER, AUTH_PASS)
INVALID_AUTH = ("usuario_invalido", "clave_incorrecta")


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    tmp_dir = tmp_path_factory.mktemp("visia_runtime")
    log_file = tmp_dir / "predicciones.jsonl"
    db_file = tmp_dir / "visia_history.db"
    os.environ["VISIA_LOG_PATH"] = str(log_file)
    os.environ["VISIA_DB_PATH"] = str(db_file)
    import api

    api.LOG_PATH = log_file
    api.DB_PATH = db_file
    api._init_db()
    return TestClient(api.app)


def _post_sample(client: TestClient, filename: str, auth=VALID_AUTH):
    img_path = PRUEBAS_DIR / filename
    assert img_path.is_file(), f"No se encontró la imagen de prueba: {img_path}"
    with img_path.open("rb") as fh:
        return client.post(
            "/predict",
            files={"file": (filename, fh.read(), "application/octet-stream")},
            auth=auth,
        )


def test_health_public(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_info_requires_auth(client: TestClient) -> None:
    resp = client.get("/info")
    assert resp.status_code == 401


def test_info_rejects_invalid_credentials(client: TestClient) -> None:
    resp = client.get("/info", auth=INVALID_AUTH)
    assert resp.status_code == 401


def test_info_authenticated_contract(client: TestClient) -> None:
    resp = client.get("/info", auth=VALID_AUTH)
    assert resp.status_code == 200
    data = resp.json()
    for field in ("equipo", "estacion", "version", "modo", "modelo", "timestamp", "model_sha256", "build"):
        assert field in data, f"Falta campo requerido en /info: {field}"
    assert data["equipo"] == "Camisas"
    assert data["estacion"] == "PC12"
    assert data["modo"] == "c"
    assert len(data["model_sha256"]) == 64


def test_predict_requires_auth(client: TestClient) -> None:
    resp = client.post("/predict", files={"file": ("test.jpg", b"abc", "image/jpeg")})
    assert resp.status_code == 401


def test_predict_rejects_invalid_credentials(client: TestClient) -> None:
    resp = client.post(
        "/predict",
        files={"file": ("test.jpg", b"abc", "image/jpeg")},
        auth=INVALID_AUTH,
    )
    assert resp.status_code == 401


def test_predict_rejects_empty_file(client: TestClient) -> None:
    resp = client.post(
        "/predict",
        files={"file": ("vacio.jpg", b"", "image/jpeg")},
        auth=VALID_AUTH,
    )
    assert resp.status_code == 400


def test_predict_rejects_invalid_image(client: TestClient) -> None:
    resp = client.post(
        "/predict",
        files={"file": ("corrupto.jpg", b"no-es-una-imagen-valida", "image/jpeg")},
        auth=VALID_AUTH,
    )
    assert resp.status_code == 400


@pytest.mark.parametrize("sample_name", SAMPLES)
def test_predict_contract_on_sample(client: TestClient, sample_name: str) -> None:
    resp = _post_sample(client, sample_name)
    assert resp.status_code == 200
    data = resp.json()

    assert data["verdict"] in ("OK", "DEFECTO")
    assert isinstance(data["confidence"], (int, float))
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["mode"] == "c"
    assert isinstance(data["detections"], list)
    assert isinstance(data["image_size"], list) and len(data["image_size"]) == 2
    assert all(isinstance(v, int) and v > 0 for v in data["image_size"])
    assert isinstance(data["inference_ms"], (int, float)) and data["inference_ms"] > 0
    assert data["status"] in ("OK", "POR_REVISAR", "DEFECTO")
    assert len(data["model_sha256"]) == 64
    assert isinstance(data["build"], str) and len(data["build"]) > 0

    for det in data["detections"]:
        assert isinstance(det["bbox"], list) and len(det["bbox"]) == 4
        assert isinstance(det["score"], (int, float)) and 0.0 <= det["score"] <= 1.0
        assert det["label"] in ("mal_desbarbado", "abolladura_mal_inyectado", "desfase")


def test_regression_img_2754_defecto_mal_desbarbado(client: TestClient) -> None:
    resp = _post_sample(client, "IMG_2754.jpeg")
    assert resp.status_code == 200
    data = resp.json()
    assert data["verdict"] == "DEFECTO"
    assert data["status"] == "DEFECTO"
    labels = {d["label"] for d in data["detections"]}
    assert "mal_desbarbado" in labels

    # Verifica que el registro de predicciones JSONL se escribió con trazabilidad
    import api

    assert api.LOG_PATH.is_file()
    last_line = api.LOG_PATH.read_text(encoding="utf-8").strip().splitlines()[-1]
    record = json.loads(last_line)
    assert record["verdict"] == "DEFECTO"
    assert record["model_sha256"] == data["model_sha256"]


def test_regression_img_5316_ok(client: TestClient) -> None:
    resp = _post_sample(client, "IMG_5316.HEIC")
    assert resp.status_code == 200
    data = resp.json()
    assert data["verdict"] == "OK"
    assert data["status"] == "OK"
    assert data["detections"] == []


def test_history_requires_auth(client: TestClient) -> None:
    assert client.get("/history").status_code == 401
    assert client.delete("/history").status_code == 401


def test_history_persists_predictions_and_qa(client: TestClient) -> None:
    pred = _post_sample(client, "IMG_2870.jpeg")
    assert pred.status_code == 200
    history_id = pred.json().get("history_id")
    assert history_id

    hist = client.get("/history?limit=50", auth=VALID_AUTH)
    assert hist.status_code == 200
    payload = hist.json()
    assert payload["total"] >= 1
    item = next((x for x in payload["items"] if x["id"] == history_id), None)
    assert item is not None
    assert item["file"] == "IMG_2870.jpeg"
    assert item["source"] == "api"
    assert item["verdict"] == "DEFECTO"
    assert item["thumb"] and item["thumb"].startswith("data:image/jpeg;base64,")

    qa_resp = client.patch(
        f"/history/{history_id}/qa",
        json={"status": "DEFECTO"},
        auth=VALID_AUTH,
    )
    assert qa_resp.status_code == 200
    assert qa_resp.json()["qa"]["status"] == "DEFECTO"

    hist_after = client.get("/history?limit=50", auth=VALID_AUTH).json()
    updated = next(x for x in hist_after["items"] if x["id"] == history_id)
    assert updated["qa"]["status"] == "DEFECTO"
    assert updated["qa"]["by"] == AUTH_USER


def test_history_delete_clears_db(client: TestClient) -> None:
    resp = client.delete("/history", auth=VALID_AUTH)
    assert resp.status_code == 200
    assert resp.json()["deleted"] >= 1

    hist = client.get("/history", auth=VALID_AUTH)
    assert hist.status_code == 200
    assert hist.json()["total"] == 0
    assert hist.json()["items"] == []
