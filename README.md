# VisIA — Modelo de Inspección Visual IMACASA (Estación PC12 Inyectado)

Modelo **YOLOv8s-seg** entrenado a resolución **`800×800`** y exportado a **ONNX** para la detección y segmentación de defectos en mangos de machetes inyectados (inyectados puros e inyectados con remaches), listo para integrarse en el backend **FastAPI**, túnel e interfaz de **VisIA**.

---

## Contenido del repositorio

| Archivo / Carpeta | Descripción |
| :--- | :--- |
| `weights/best_pc12_800.onnx` | **Modelo recomendado para producción/CPU** (ONNX `opset=12`, `45.3 MB`, `imgsz=800`). |
| `weights/best_pc12_800.pt` | Pesos PyTorch equivalentes (`22.8 MB`, útil si el servidor tiene GPU CUDA). |
| `inference_service.py` | Módulo reutilizable (`PC12InspectionService`) + `APIRouter` / app FastAPI lista para usar. |
| `requirements.txt` | Dependencias mínimas necesarias para ejecutar la inferencia y la API. |
| `evaluacion_reporte_*_800*.json` | Reportes JSON con las métricas oficiales en `val` y `test` (GPU y CPU ONNX). |
| `split_dataset.py`, `train_yolo.py`, `evaluar_modelo.py` | Scripts reproducibles de entrenamiento y evaluación (ver `README_PIPELINE.md`). |

---

## 1. Instalación rápida (entorno de inferencia)

Requiere **Python 3.10–3.12**.

```bash
# 1. Crear y activar entorno virtual
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 2. Instalar dependencias
pip install -r requirements.txt
```

---

## 2. Clases del modelo y umbrales recomendados (VisIA)

La clase `OK` **no** es una clase predicha por el modelo: una pieza se clasifica como `OK` cuando no existen detecciones por encima del umbral `review_conf` después del filtro de área mínima.

| ID | Nombre de clase | Descripción visual | `review_conf` | `defect_conf` | `min_mask_area_px` |
|---:|---|---|---:|---:|---:|
| `0` | `mal_desbarbado` | Rebabas, exceso de plástico o coladas sobresaliendo en bordes o unión con la hoja. | `0.12` | `0.35` | `150` |
| `1` | `abolladura_mal_inyectado` | Abolladuras, rechupes, marcas de flujo o plástico derretido/dañado junto al remache. | `0.12` | `0.35` | `150` |
| `2` | `desfase` | Separación o escalón visible entre las dos mitades de la cacha. | `0.12` | `0.35` | `150` |

### Lógica de los 3 estados de VisIA

1. **`Defecto`**: al menos una detección válida (`area_px >= 150`) con `confianza >= 0.35` *(en `test` tiene solo **2.08% FPR**; si se requiere **0.00% FPR** automático, subir `defect_conf` a `0.45`)*.
2. **`Por revisar`**: ninguna detección llega a `0.35`, pero existe al menos una en `[0.12, 0.35)` *(permite capturar hasta **82.1%** de los defectos enviando solo 12.5% de piezas `OK` a revisión visual rápida)*.
3. **`OK`**: ninguna detección supera `0.12` (o las máscaras detectadas fueron menores a `150 px` y se descartaron como ruido).

---

## 3. Cómo usar `inference_service.py`

### Opción A — Integrarlo en tu propia app FastAPI (recomendado)

```python
from fastapi import FastAPI
from inference_service import (
    InferenceConfig,
    PC12InspectionService,
    create_inspection_router,
)

app = FastAPI(title="VisIA Backend")

# Usa por defecto weights/best_pc12_800.onnx, imgsz=800, review_conf=0.12, defect_conf=0.35, min_mask_area_px=150
pc12_service = PC12InspectionService(InferenceConfig())

# Monta GET /api/v1/pc12/health y POST /api/v1/pc12/inspect
app.include_router(create_inspection_router(pc12_service, prefix="/api/v1/pc12"))
```

### Opción B — Uso directo en Python (sin FastAPI)

```python
from inference_service import PC12InspectionService

service = PC12InspectionService()  # carga weights/best_pc12_800.onnx automáticamente
resultado = service.inspect_file("foto_mango.jpg")  # o service.inspect_bytes(raw_bytes) / service.inspect_bgr(frame)
print(resultado.model_dump_json(indent=2))
```

### Opción C — Levantarlo de inmediato con Uvicorn

```bash
uvicorn inference_service:app --host 0.0.0.0 --port 8000
```

Variables de entorno opcionales: `PC12_MODEL_PATH` (defecto `weights/best_pc12_800.onnx`), `PC12_IMGSZ` (defecto `800`), `PC12_DEVICE` (`""` auto, `"cpu"` o `"0"`).

**Prueba con `curl`:**
```bash
curl -X GET http://localhost:8000/api/v1/pc12/health
curl -X POST http://localhost:8000/api/v1/pc12/inspect -F "file=@ruta/a/foto.jpg"
```

**Ejemplo de respuesta JSON (`InspectionResult`):**
```json
{
  "veredicto": "Defecto",
  "tipo_defecto": "abolladura_mal_inyectado",
  "confianza": 0.7812,
  "latencia_ms": 318.4,
  "imagen_ancho": 3024,
  "imagen_alto": 4032,
  "mascaras_descartadas_por_area": 0,
  "detecciones": [
    {
      "clase": "abolladura_mal_inyectado",
      "estado": "Defecto",
      "confianza": 0.7812,
      "area_px": 23472,
      "bbox": { "x1": 1410.5, "y1": 2105.0, "x2": 1612.2, "y2": 2318.8 },
      "poligono": [[1450.0, 2110.5], [1595.0, 2130.0], [1602.0, 2295.0]]
    }
  ]
}
```

> **Nota para la UI:** las coordenadas de `bbox` y `poligono` están en **píxeles absolutos** respecto a `(imagen_ancho, imagen_alto)` ya orientados (el servicio corrige automáticamente EXIF en fotos tomadas con celular).

---

## 4. Resumen de métricas del modelo `best_pc12_800`

Entrenado con `YOLOv8s-seg` (`imgsz=800`, 120 épocas con `patience=30`, aumentación segura sin distorsión geométrica: `perspective=0.0`, `shear=0.0`) sobre **571 imágenes limpias** (396 `train` / 88 `val` / 87 `test`).

| Split | Box mAP@50 | Box mAP@50-95 | Mask mAP@50 | Mask mAP@50-95 | Precisión (Box / Mask) | Latencia GPU (RTX 3050 Ti) | Latencia CPU (ONNX i5) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **VAL** (88 imgs) | **0.673** | 0.371 | **0.647** | 0.365 | 0.884 / 0.859 | 35.2 ms | — |
| **TEST** (87 imgs) | **0.425** | 0.191 | **0.402** | 0.216 | 0.634 / 0.634 | 39.5 ms | **331.5 ms** (~3 FPS) |

### Comportamiento por umbral en `TEST` (`48 OK` + `39 defecto`, `min_mask_area=150 px`)

| Umbral (`conf`) | FPR sobre `OK` | FNR sobre defectos | Captura de defectos |
| :--- | ---: | ---: | ---: |
| `>= 0.12` (`review_conf`) | 6/48 (`12.50%`) | **7/39 (`17.95%`)** | **82.1%** |
| `>= 0.25` (referencia) | 4/48 (`8.33%`) | 13/39 (`33.33%`) | 66.7% |
| `>= 0.35` (`defect_conf`) | **1/48 (`2.08%`)** | 15/39 (`38.46%`) | 61.5% |
| `>= 0.45` (estricto) | **0/48 (`0.00%`)** | 21/39 (`53.85%`) | 46.2% |

Para detalles del pipeline completo de preparación, split y reentrenamiento, consulta [README_PIPELINE.md](README_PIPELINE.md).
