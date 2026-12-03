"""VisIA · API de inferencia (Entrega 2, Reto IMACASA) — Equipo Camisas, estación PC12 Inyectado.

Implementa el contrato pedido en la Entrega 2 sobre el servicio del repositorio
(`inference_service.PC12InspectionService`, YOLOv8s-seg 800 en ONNX) y sirve la
interfaz web VisIA en la misma URL del túnel:

    GET  /health   sin autenticación  -> {"status": "ok"}
    GET  /info     Basic Auth         -> equipo, estación, versión, modo, modelo, timestamp
    POST /predict  Basic Auth         -> veredicto según el contrato (modo c)
    GET  /         interfaz VisIA (carpeta ui/)

Ejecutar:
    uvicorn api:app --host 0.0.0.0 --port 8000

Variables de entorno:
    AUTH_USER / AUTH_PASS         credenciales de Basic Auth (por defecto imacasa / Camisas2026)
    VISIA_REVIEW_AS               veredicto binario para el estado "Por revisar": DEFECTO (defecto) u OK
    PC12_MODEL_PATH, PC12_IMGSZ, PC12_DEVICE   igual que en inference_service.py
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from inference_service import (
    DEFAULT_IMGSZ,
    DEFAULT_MODEL_PATH,
    InferenceConfig,
    PC12InspectionService,
    _resolve_model_path,
)

ROOT = Path(__file__).resolve().parent
API_VERSION = "1.0.0"
TEAM = "Camisas"
STATION = "PC12"
STATION_NAME = "Inyectado"
MODE = "c"  # detección + clasificación + localización (bbox + clase por defecto)

# Mismas variables y valores por defecto que verificar_credenciales() de inference_service.py
USER = os.environ.get("AUTH_USER", "imacasa")
PASSWORD = os.environ.get("AUTH_PASS", "Camisas2026")
REVIEW_AS = os.environ.get("VISIA_REVIEW_AS", "DEFECTO").upper()
BUILD = os.environ.get("VISIA_BUILD", os.environ.get("GITHUB_SHA", "local")).strip() or "local"
LOG_PATH = Path(os.environ.get("VISIA_LOG_PATH", str(ROOT / "logs" / "predicciones.jsonl")))

# ---------------------------------------------------------------- modelo
_model_path = _resolve_model_path(os.environ.get("PC12_MODEL_PATH", DEFAULT_MODEL_PATH).strip())
MODEL_SHA256 = hashlib.sha256(_model_path.read_bytes()).hexdigest()
service = PC12InspectionService(
    InferenceConfig(
        model_path=str(_model_path),
        imgsz=int(os.environ.get("PC12_IMGSZ", str(DEFAULT_IMGSZ))),
        device=os.environ.get("PC12_DEVICE", "").strip(),
    )
)

# Guarda el score máximo de todos los candidatos de la última inferencia.
# Sirve para reportar la confianza de un veredicto OK como 1 - score máximo.
_last_max_score = {"value": 0.0}
_original_predict_raw = service._predict_raw


def _predict_raw_with_max(img_bgr):
    result = _original_predict_raw(img_bgr)
    boxes = result.boxes
    _last_max_score["value"] = float(boxes.conf.max()) if boxes is not None and len(boxes) else 0.0
    return result


service._predict_raw = _predict_raw_with_max

# ---------------------------------------------------------------- app
app = FastAPI(title="VisIA · Inspección PC12 Inyectado", version=API_VERSION)
security = HTTPBasic(realm="VisIA", auto_error=False)


def require_auth(
    request: Request, credentials: HTTPBasicCredentials | None = Depends(security)
) -> str:
    """Basic Auth. La interfaz web manda X-VisIA-Client para que el navegador no
    abra su propio cuadro de login cuando la contraseña es incorrecta."""
    valid = credentials is not None and (
        secrets.compare_digest(credentials.username.encode(), USER.encode())
        & secrets.compare_digest(credentials.password.encode(), PASSWORD.encode())
    )
    if not valid:
        headers = {} if request.headers.get("X-VisIA-Client") else {"WWW-Authenticate": 'Basic realm="VisIA"'}
        raise HTTPException(status_code=401, detail="Credenciales inválidas", headers=headers)
    return credentials.username


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/info")
def info(user: str = Depends(require_auth)) -> dict:
    return {
        "equipo": TEAM,
        "estacion": STATION,
        "estacion_nombre": STATION_NAME,
        "version": API_VERSION,
        "modo": MODE,
        "modelo": f"YOLOv8s-seg · {service.model_path.name} · imgsz {service.config.imgsz}",
        "clases": list(service.config.class_thresholds.keys()),
        "umbrales": {
            name: thr.model_dump() for name, thr in service.config.class_thresholds.items()
        },
        "por_revisar_como": REVIEW_AS,
        "usuario": user,
        "model_sha256": MODEL_SHA256,
        "build": BUILD,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _preview_jpeg(raw: bytes, max_side: int = 1400) -> str:
    """JPEG reducido y ya orientado (EXIF) para navegadores que no abren HEIC."""
    with Image.open(BytesIO(raw)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def to_contract(result: dict) -> dict:
    """InspectionResult del repositorio -> contrato de /predict de la Entrega 2."""
    estado = {"OK": "OK", "Por revisar": "POR_REVISAR", "Defecto": "DEFECTO"}[result["veredicto"]]
    if estado == "OK":
        verdict = "OK"
        confidence = round(1.0 - _last_max_score["value"], 4)
    elif estado == "DEFECTO":
        verdict = "DEFECTO"
        confidence = result["confianza"]
    else:
        verdict = "DEFECTO" if REVIEW_AS == "DEFECTO" else "OK"
        confidence = result["confianza"]

    detections = []
    for d in result["detecciones"]:
        b = d["bbox"]
        detections.append(
            {
                "bbox": [b["x1"], b["y1"], round(b["x2"] - b["x1"], 1), round(b["y2"] - b["y1"], 1)],
                "score": d["confianza"],
                "label": d["clase"],
                # campos extra (no rompen el contrato): estado por detección y máscara
                "status": "DEFECTO" if d["estado"] == "Defecto" else "POR_REVISAR",
                "area_px": d["area_px"],
                "polygon": d["poligono"],
            }
        )

    return {
        "verdict": verdict,
        "confidence": confidence,
        "mode": MODE,
        "detections": detections,
        "image_size": [result["imagen_ancho"], result["imagen_alto"]],
        "inference_ms": result["latencia_ms"],
        # campos extra
        "status": estado,
        "primary_label": result["tipo_defecto"],
        "discarded_small_masks": result["mascaras_descartadas_por_area"],
        "station": STATION,
        "model": service.model_path.name,
        "model_sha256": MODEL_SHA256,
        "build": BUILD,
    }


def _append_prediction_log(user: str, filename: str, body: dict) -> None:
    """Registra cada inspección como una línea JSON en logs/predicciones.jsonl."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "usuario": user,
        "estacion": STATION,
        "archivo": filename,
        "verdict": body["verdict"],
        "status": body["status"],
        "confidence": body["confidence"],
        "clases": sorted({d["label"] for d in body["detections"]}),
        "inference_ms": body["inference_ms"],
        "model": body["model"],
        "model_sha256": body["model_sha256"],
        "build": body["build"],
    }
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    preview: bool = Query(False, description="Incluye un JPEG reducido de la imagen (útil para HEIC)"),
    user: str = Depends(require_auth),
) -> dict:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Archivo de imagen vacío.")
    try:
        result = service.inspect_bytes(raw).model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    body = to_contract(result)
    _append_prediction_log(user, file.filename or "", body)
    if preview:
        body["preview"] = _preview_jpeg(raw)
    return body


# ---------------------------------------------------------------- interfaz web
if (ROOT / "pruebas").is_dir():
    app.mount("/samples", StaticFiles(directory=ROOT / "pruebas"), name="samples")
app.mount("/ui", StaticFiles(directory=ROOT / "ui", html=True), name="ui")


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/ui/")
