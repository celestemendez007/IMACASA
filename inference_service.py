"""Fase 4 - Módulo reutilizable de inferencia YOLOv8s-seg (ONNX/PT) para FastAPI / VisIA.

Diseñado para la estación PC12 Inyectado (IMACASA):
- Carga por defecto el modelo final `weights/best_pc12_800.onnx` (`imgsz=800`).
- Aplica corrección de orientación EXIF en imágenes subidas desde cámara/celular.
- Aplica umbrales de confianza calibrados por clase para emitir los 3 estados de VisIA:
    * `OK`          : sin detecciones válidas por encima de `review_conf` (defecto: 0.12).
    * `Por revisar` : al menos una detección válida en `[review_conf, defect_conf)`.
    * `Defecto`     : al menos una detección válida con `confianza >= defect_conf` (defecto: 0.35).
- Aplica filtro de área mínima de máscara (`min_mask_area_px=150`) para descartar
  falsos positivos diminutos en bordes/logos.
- Devuelve JSON estructurado con veredicto, tipo de defecto, confianza, latencia
  en ms, cajas delimitadoras y polígonos de segmentación.

Uso directo en tu backend FastAPI:
    from inference_service import PC12InspectionService, InferenceConfig, create_inspection_router

    service = PC12InspectionService(InferenceConfig())  # usa weights/best_pc12_800.onnx (imgsz=800)
    app.include_router(create_inspection_router(service, prefix="/api/v1/pc12"))

Ejecución independiente (lista para probar con uvicorn):
    uvicorn inference_service:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import time
from typing import Literal

import cv2
from fastapi import (
    APIRouter, FastAPI, File, HTTPException, UploadFile,
    Depends, status
)
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from fastapi.security import HTTPBasic, HTTPBasicCredentials
import secrets

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

VisiaState = Literal["OK", "Por revisar", "Defecto"]

DEFAULT_MODEL_PATH = "weights/best_pc12_800.onnx"
DEFAULT_IMGSZ = 800
DEFAULT_REVIEW_CONF = 0.12
DEFAULT_DEFECT_CONF = 0.35
DEFAULT_MIN_MASK_AREA_PX = 150


def _resolve_model_path(model_path: str | Path) -> Path:
    """Resuelve la ruta del modelo respecto al CWD o al directorio del módulo."""
    p = Path(model_path)
    if p.is_file():
        return p.resolve()
    rel_to_module = Path(__file__).resolve().parent / p
    if rel_to_module.is_file():
        return rel_to_module.resolve()
    return p.resolve()


class ClassThresholdConfig(BaseModel):
    """Umbrales diferenciados por clase de defecto."""

    review_conf: float = Field(
        DEFAULT_REVIEW_CONF,
        ge=0.01,
        le=0.99,
        description="Umbral mínimo para estado 'Por revisar' (defecto: 0.12)",
    )
    defect_conf: float = Field(
        DEFAULT_DEFECT_CONF,
        ge=0.01,
        le=0.99,
        description="Umbral mínimo para estado 'Defecto' (defecto: 0.35)",
    )
    min_mask_area_px: int = Field(
        DEFAULT_MIN_MASK_AREA_PX,
        ge=0,
        description="Área mínima de máscara en píxeles de la imagen original (defecto: 150)",
    )


class InferenceConfig(BaseModel):
    """Configuración del servicio de inferencia PC12."""

    model_path: str = Field(
        DEFAULT_MODEL_PATH,
        description="Ruta al archivo .onnx o .pt de YOLOv8s-seg (defecto: weights/best_pc12_800.onnx)",
    )
    imgsz: int = Field(DEFAULT_IMGSZ, ge=128, le=1920)
    iou: float = Field(0.50, ge=0.05, le=0.95)
    device: str = Field("", description="'cpu', '0' o '' (auto)")
    default_threshold: ClassThresholdConfig = Field(
        default_factory=lambda: ClassThresholdConfig(
            review_conf=DEFAULT_REVIEW_CONF,
            defect_conf=DEFAULT_DEFECT_CONF,
            min_mask_area_px=DEFAULT_MIN_MASK_AREA_PX,
        )
    )
    class_thresholds: dict[str, ClassThresholdConfig] = Field(
        default_factory=lambda: {
            "mal_desbarbado": ClassThresholdConfig(
                review_conf=DEFAULT_REVIEW_CONF,
                defect_conf=DEFAULT_DEFECT_CONF,
                min_mask_area_px=DEFAULT_MIN_MASK_AREA_PX,
            ),
            "abolladura_mal_inyectado": ClassThresholdConfig(
                review_conf=DEFAULT_REVIEW_CONF,
                defect_conf=DEFAULT_DEFECT_CONF,
                min_mask_area_px=DEFAULT_MIN_MASK_AREA_PX,
            ),
            "desfase": ClassThresholdConfig(
                review_conf=DEFAULT_REVIEW_CONF,
                defect_conf=DEFAULT_DEFECT_CONF,
                min_mask_area_px=DEFAULT_MIN_MASK_AREA_PX,
            ),
        }
    )
    polygon_simplify_epsilon: float = Field(
        1.5,
        ge=0.0,
        description="Simplificación Douglas-Peucker (px) para polígonos JSON compactos; 0 desactiva.",
    )


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionItem(BaseModel):
    clase: str
    estado: Literal["Por revisar", "Defecto"]
    confianza: float
    area_px: int
    bbox: BoundingBox
    poligono: list[list[float]] = Field(
        description="Lista de vértices [x, y] en píxeles de la imagen original."
    )


class InspectionResult(BaseModel):
    veredicto: VisiaState
    tipo_defecto: str | None = Field(
        None,
        description="Defecto principal detectado (mayor severidad/confianza) o None si veredicto es OK.",
    )
    confianza: float = Field(0.0, description="Confianza del defecto principal (0.0 si OK).")
    latencia_ms: float = Field(
        ...,
        description="Latencia total de inferencia y postproceso en milisegundos.",
    )
    imagen_ancho: int
    imagen_alto: int
    mascaras_descartadas_por_area: int = 0
    detecciones: list[DetectionItem] = Field(default_factory=list)


class PC12InspectionService:
    """Servicio reutilizable de inferencia YOLOv8s-seg (ONNX/PT) para estación PC12."""

    def __init__(self, config: InferenceConfig | None = None, warmup: bool = True) -> None:
        cfg = config or InferenceConfig()
        model_file = _resolve_model_path(cfg.model_path)
        if not model_file.is_file():
            raise FileNotFoundError(f"No se encontró el modelo en: {model_file}")

        from ultralytics import YOLO

        self.config = cfg
        self.model_path = model_file
        # Para .onnx usar CPU por defecto si no se especificó dispositivo (evita AutoUpdate de onnxruntime-gpu)
        self._effective_device = cfg.device or ("cpu" if model_file.suffix.lower() == ".onnx" else "")
        self._model = YOLO(str(model_file), task="segment")

        # Confianza mínima global para que YOLO no descarte candidatos de 'Por revisar'
        all_reviews = [cfg.default_threshold.review_conf] + [
            t.review_conf for t in cfg.class_thresholds.values()
        ]
        self._min_query_conf = max(0.01, min(all_reviews) - 0.02)

        if warmup:
            dummy = np.zeros((cfg.imgsz, cfg.imgsz, 3), dtype=np.uint8)
            self._predict_raw(dummy)

    def _predict_raw(self, img_bgr: np.ndarray):
        kwargs = {
            "imgsz": self.config.imgsz,
            "conf": self._min_query_conf,
            "iou": self.config.iou,
            "verbose": False,
            "retina_masks": True,
        }
        if self._effective_device:
            kwargs["device"] = self._effective_device
        return self._model.predict(img_bgr, **kwargs)[0]

    def _threshold_for(self, class_name: str) -> ClassThresholdConfig:
        if class_name in self.config.class_thresholds:
            return self.config.class_thresholds[class_name]
        norm = class_name.strip().lower().replace(" ", "_")
        for key, cfg in self.config.class_thresholds.items():
            if key.strip().lower().replace(" ", "_") == norm:
                return cfg
        return self.config.default_threshold

    def _simplify_polygon(self, pts_xy: np.ndarray) -> list[list[float]]:
        pts = np.asarray(pts_xy, dtype=np.float32)
        if len(pts) < 3:
            return []
        eps = self.config.polygon_simplify_epsilon
        if eps > 0:
            approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), epsilon=eps, closed=True)
            pts = approx.reshape(-1, 2)
        return [[round(float(x), 1), round(float(y), 1)] for x, y in pts]

    def inspect_bgr(self, img_bgr: np.ndarray) -> InspectionResult:
        """Ejecuta inferencia sobre un frame BGR (OpenCV) y devuelve InspectionResult."""
        if img_bgr is None or img_bgr.size == 0:
            raise ValueError("Imagen BGR vacía o inválida.")

        img_h, img_w = img_bgr.shape[:2]
        t0 = time.perf_counter()
        result = self._predict_raw(img_bgr)

        names = result.names or {}
        detections: list[DetectionItem] = []
        discarded_small = 0

        if result.boxes is not None and len(result.boxes) > 0:
            boxes_xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)
            masks_xy = result.masks.xy if result.masks is not None else [None] * len(boxes_xyxy)

            for i in range(len(boxes_xyxy)):
                cls_id = int(cls_ids[i])
                cls_name = str(names.get(cls_id, f"clase_{cls_id}"))
                conf = float(confs[i])
                thr = self._threshold_for(cls_name)

                if conf < thr.review_conf:
                    continue

                poly_raw = masks_xy[i]
                if poly_raw is not None and len(poly_raw) >= 3:
                    poly_np = np.asarray(poly_raw, dtype=np.float32)
                    area_px = int(round(cv2.contourArea(poly_np)))
                    poligono = self._simplify_polygon(poly_np)
                else:
                    x1, y1, x2, y2 = boxes_xyxy[i]
                    area_px = int(round(max(0.0, x2 - x1) * max(0.0, y2 - y1)))
                    poligono = [
                        [round(float(x1), 1), round(float(y1), 1)],
                        [round(float(x2), 1), round(float(y1), 1)],
                        [round(float(x2), 1), round(float(y2), 1)],
                        [round(float(x1), 1), round(float(y2), 1)],
                    ]

                if area_px < thr.min_mask_area_px:
                    discarded_small += 1
                    continue

                estado: Literal["Por revisar", "Defecto"] = (
                    "Defecto" if conf >= thr.defect_conf else "Por revisar"
                )
                x1, y1, x2, y2 = [round(float(v), 1) for v in boxes_xyxy[i]]
                detections.append(
                    DetectionItem(
                        clase=cls_name,
                        estado=estado,
                        confianza=round(conf, 4),
                        area_px=area_px,
                        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                        poligono=poligono,
                    )
                )

        detections.sort(key=lambda d: (d.estado == "Defecto", d.confianza), reverse=True)

        if any(d.estado == "Defecto" for d in detections):
            veredicto: VisiaState = "Defecto"
        elif detections:
            veredicto = "Por revisar"
        else:
            veredicto = "OK"

        primary = detections[0] if detections else None
        latencia_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return InspectionResult(
            veredicto=veredicto,
            tipo_defecto=primary.clase if primary else None,
            confianza=primary.confianza if primary else 0.0,
            latencia_ms=latencia_ms,
            imagen_ancho=img_w,
            imagen_alto=img_h,
            mascaras_descartadas_por_area=discarded_small,
            detecciones=detections,
        )

    def inspect_bytes(self, image_bytes: bytes) -> InspectionResult:
        """Decodifica bytes JPG/PNG respetando orientación EXIF y ejecuta la inspección."""
        try:
            with Image.open(BytesIO(image_bytes)) as pil_im:
                pil_im = ImageOps.exif_transpose(pil_im)
                if pil_im.mode != "RGB":
                    pil_im = pil_im.convert("RGB")
                rgb = np.asarray(pil_im, dtype=np.uint8)
                img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:  # noqa: BLE001
            buf = np.frombuffer(image_bytes, dtype=np.uint8)
            img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise ValueError("No se pudo decodificar la imagen enviada.") from None
        return self.inspect_bgr(img_bgr)

    def inspect_file(self, image_path: str | Path) -> InspectionResult:
        """Inspecciona una imagen desde disco."""
        return self.inspect_bytes(Path(image_path).read_bytes())


def create_inspection_router(
    service: PC12InspectionService | None = None,
    prefix: str = "/api/v1/pc12",
) -> APIRouter:
    """Crea un APIRouter listo para montar en el backend FastAPI de VisIA."""
    router = APIRouter(prefix=prefix, tags=["VisIA PC12 Inyectado"])

    def _get_service() -> PC12InspectionService:
        if service is None:
            raise HTTPException(
                status_code=503,
                detail="Servicio PC12 no inicializado. Verifica que exista weights/best_pc12_800.onnx o PC12_MODEL_PATH.",
            )
        return service

    @router.get("/health")
    async def health() -> dict[str, object]:
        svc = _get_service()
        return {
            "status": "ok",
            "station": "PC12_Inyectado",
            "model": svc.model_path.name,
            "imgsz": svc.config.imgsz,
            "classes_configured": list(svc.config.class_thresholds.keys()),
            "thresholds": {
                k: v.model_dump() for k, v in svc.config.class_thresholds.items()
            },
        }

    @router.post("/inspect", response_model=InspectionResult)
    async def inspect_endpoint(file: UploadFile = File(...)) -> InspectionResult:
        svc = _get_service()
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Archivo de imagen vacío.")
        try:
            return svc.inspect_bytes(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router


security = HTTPBasic()
def verificar_credenciales(
    credentials: HTTPBasicCredentials = Depends(security)
):
    usuario_correcto = os.environ.get("AUTH_USER", "imacasa")
    password_correcto = os.environ.get("AUTH_PASS", "Camisas2026")

    valid_user = secrets.compare_digest(
        credentials.username,
        usuario_correcto
    )

    valid_password = secrets.compare_digest(
        credentials.password,
        password_correcto
    )

    if not (valid_user and valid_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Credenciales inválidas",
            headers={"WWW-Authenticate": "Basic"},
        )

    return credentials.username


def create_app() -> FastAPI:
    """App FastAPI lista para levantar con uvicorn inference_service:app."""

    application = FastAPI(
        title="VisIA - Estación PC12 Inyectado (YOLOv8s-seg 800)"
    )

    model_env = os.environ.get("PC12_MODEL_PATH", DEFAULT_MODEL_PATH).strip()
    imgsz = int(os.environ.get("PC12_IMGSZ", str(DEFAULT_IMGSZ)))
    device = os.environ.get("PC12_DEVICE", "").strip()

    resolved = _resolve_model_path(model_env)
    svc = None

    if resolved.is_file():
        svc = PC12InspectionService(
            InferenceConfig(
                model_path=str(resolved),
                imgsz=imgsz,
                device=device
            )
        )

    application.include_router(
        create_inspection_router(svc),
        dependencies=[Depends(verificar_credenciales)]
    )

    return application


app = create_app()
