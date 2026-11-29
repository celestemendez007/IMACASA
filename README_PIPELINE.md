# Pipeline de Visión por Computadora — IMACASA (Estación PC12 Inyectado)

Arquitectura de inspección visual basada en **YOLOv8s-seg + ONNX + FastAPI (VisIA)** para mangos de machetes inyectados puros e inyectados con remaches.

## Reglas estrictas del pipeline

1. **Nunca modificar la carpeta original `Inyección/`:** todo el pipeline trabaja sobre `Inyeccion_JPG/`.
2. **La clase `OK` NO se etiqueta:** las fotos buenas entran al entrenamiento como imágenes *background* con un archivo `.txt` completamente vacío.
3. **Prohibido aplicar data augmentation antes del etiquetado y del split:** ninguna imagen se rota ni distorsiona en disco. Toda la aumentación se ejecuta *on-the-fly* únicamente durante el entrenamiento en `train_yolo.py` con `perspective=0.0` y `shear=0.0`.
4. **Cero movimientos automáticos sin confirmación:** las sospechosas detectadas en auditoría solo se mueven cuando confirmes explícitamente el plan con `aplicar_limpieza.py --aplicar`.

---

## Estructura de scripts del proyecto

| Fase | Script / Archivo | Propósito |
| :--- | :--- | :--- |
| Pre-procesamiento | `convertir_heic_a_jpg.py` | Convierte `.HEIC`/`.HEIF` a `.jpg` (calidad 95 + `exif_transpose`) hacia `Inyeccion_JPG/`. |
| **Fase 1** | `auditar_buenos.py` | Audita raíz + `Buenos` imagen por imagen con Gemini; genera `auditoria_buenos.csv` y `sospechosas_grid.jpg`. |
| **Fase 1** | `aplicar_limpieza.py` | Genera `plan_limpieza.csv` editable y mueve solo las imágenes que tú confirmes (`--aplicar`, reversible con `--deshacer`). |
| **Fase 1** | `eda_limpieza.py` | Detecta duplicados exactos (SHA-256), fotos borrosas (Laplaciano), resoluciones y sesgos Vertical/Horizontal. |
| **Fase 2** | `preparar_etiquetado.py` | Prepara `para_etiquetar/defectos_a_etiquetar/` y `para_etiquetar/background_ok/` (con `.txt` vacíos automáticos). |
| **Fase 3** | `split_dataset.py` | Divide el dataset etiquetado en **70% Train / 15% Val / 15% Test** estratificado (y agrupado por `piece_id` opcional) y genera `data.yaml`. |
| **Fase 3** | `train_yolo.py` | Entrena `yolov8s-seg.pt` con aumentación segura solo en Train y exporta `best.pt` → `best.onnx`. |
| **Fase 3** | `evaluar_modelo.py` | Calcula mAP@50, mAP@50-95 (Box/Mask), Precisión, Recall, latencia en ms y **FPR en imágenes OK**; guarda fallos en `errores_visuales/`. |
| **Fase 4** | `inference_service.py` | Módulo reutilizable para FastAPI / VisIA con umbrales por clase (`OK`, `Por revisar`, `Defecto`) y filtro de área mínima de máscara. |

---

## Guía paso a paso

### FASE 1: Revisión manual y limpieza de `Inyeccion_JPG`

1. Revisa la hoja de contacto `sospechosas_grid.jpg` y el reporte `auditoria_buenos.csv`.
2. Genera el plan editable de movimientos (no mueve nada todavía):
   ```powershell
   python aplicar_limpieza.py --generar-plan
   ```
3. Abre `plan_limpieza.csv` (en Excel o editor de texto):
   - Deja `accion = MOVER` en las fotos donde confirmes el defecto y cambia a `CONSERVAR` si alguna era buena.
   - Verifica `carpeta_destino` (`Mal desbarbado`, `Abolladura`, `Desfase`, `Remache defectuoso`, etc.).
4. Previsualiza en modo simulación (dry-run) y luego aplica:
   ```powershell
   python aplicar_limpieza.py --plan plan_limpieza.csv
   python aplicar_limpieza.py --plan plan_limpieza.csv --aplicar
   ```
   *(Si deseas revertir los movimientos, ejecuta `python aplicar_limpieza.py --deshacer --aplicar`.)*
5. Opcionalmente revisa el duplicado exacto (`Buenos/IMG_2191(1).jpg`) y las 3 fotos borrosas reportadas por `eda_limpieza.py` (`eda_reporte.json`).

---

### FASE 2: Preparación y PAUSA DE ETIQUETADO MANUAL (Polígonos YOLO-Seg)

1. Una vez confirmada y aplicada la limpieza de la Fase 1, genera las carpetas listas para etiquetar:
   ```powershell
   python preparar_etiquetado.py --omitir-duplicados-exactos
   ```
   Esto creará la carpeta `para_etiquetar/`:
   - `para_etiquetar/defectos_a_etiquetar/` → **subir SOLO esta carpeta a Roboflow o CVAT**.
   - `para_etiquetar/background_ok/images/` y `labels/` → ya contienen todas las imágenes buenas con su `.txt` vacío listo (no necesitas subirlas ni etiquetarlas manualmente).
   - `para_etiquetar/classes.txt` → lista de las 4 clases de defecto (sin clase `OK`).
   - `para_etiquetar/manifiesto_etiquetado.csv` → opcionalmente puedes llenar la columna `piece_id` si tomaste varias fotos del mismo machete para evitar *data leakage* en la Fase 3.

> ### ⏸️ PUNTO DE PAUSA — ETIQUETADO MANUAL EN ROBOFLOW O CVAT
>
> 1. Crea un proyecto de tipo **Instance Segmentation** (Segmentación de Instancias) con estas 4 clases (NO agregues clase `OK`):
>    - `mal_desbarbado`
>    - `abolladura_mal_inyectado`
>    - `desfase`
>    - `remache_defectuoso`
> 2. Sube únicamente las imágenes de `para_etiquetar/defectos_a_etiquetar/`.
> 3. **Regla crítica de anotación:** dibuja polígonos ajustados **EXCLUSIVAMENTE sobre el defecto** (la rebaba, la zona abollada/rechupe, el escalón/separación del desfase o el remache/plástico dañado). **Nunca** etiquetes el mango completo.
> 4. **NO actives** pasos de *Augmentation* ni *Split* automático dentro de Roboflow/CVAT (deja 100% en un solo bloque sin rotaciones ni copias sintéticas).
> 5. Exporta y descarga el dataset en formato **YOLOv8 Segmentation** (archivos `.txt` con polígonos normalizados) y descomprímelo en una carpeta local, por ejemplo `./export_roboflow/`.

---

### FASE 3: Split 70/15/15, Entrenamiento YOLOv8s-seg y Evaluación Anti-Sesgo

1. **División estratificada 70/15/15** (combinando el export etiquetado + las imágenes `background_ok`):
   ```powershell
   python split_dataset.py `
     --labeled-dir ./export_roboflow `
     --background-dir ./para_etiquetar/background_ok `
     --output ./dataset_yolo `
     --limpiar-destino
   ```
   *(Si llenaste `piece_id` en el manifiesto para agrupar fotos por pieza, añade `--piece-map ./para_etiquetar/manifiesto_etiquetado.csv`.)*

2. **Entrenamiento `yolov8s-seg.pt` + exportación automática a ONNX:**
   ```powershell
   # Entrenamiento base en 640x640
   python train_yolo.py --data ./dataset_yolo/data.yaml --imgsz 640 --epochs 100

   # Experimento alternativo de mayor detalle (800x800)
   python train_yolo.py --data ./dataset_yolo/data.yaml --imgsz 800 --epochs 100 --name pc12_inyeccion_800
   ```
   Configuración aplicada automáticamente solo en Train: `mosaic=1.0`, `scale=0.5`, `fliplr=0.5`, `hsv_v=0.15`, `degrees=5.0`, `perspective=0.0`, `shear=0.0`, `close_mosaic=15`. Al finalizar exporta `best.pt` → `best.onnx`.

3. **Evaluación anti-sesgo y análisis visual de errores (`errores_visuales/`):**
   ```powershell
   python evaluar_modelo.py `
     --weights ./runs/segment/pc12_inyeccion_yolov8s_seg/weights/best.onnx `
     --data ./dataset_yolo/data.yaml `
     --split test `
     --imgsz 640 `
     --min-mask-area 150
   ```
   Revisa el reporte en consola (`mAP@50`, `mAP@50-95` Box/Mask, Precisión, Recall, latencia en ms y **FPR en imágenes OK**) y las imágenes anotadas en `errores_visuales/`.

---

### FASE 4: Integración de Inferencia en FastAPI / VisIA

Monta el router directamente en tu aplicación FastAPI existente:

```python
from fastapi import FastAPI
from inference_service import (
    ClassThresholdConfig,
    InferenceConfig,
    PC12InspectionService,
    create_inspection_router,
)

app = FastAPI(title="VisIA Backend")

pc12_service = PC12InspectionService(
    InferenceConfig(
        model_path="runs/segment/pc12_inyeccion_yolov8s_seg/weights/best.onnx",
        imgsz=640,
        class_thresholds={
            "mal_desbarbado": ClassThresholdConfig(review_conf=0.28, defect_conf=0.52, min_mask_area_px=180),
            "abolladura_mal_inyectado": ClassThresholdConfig(review_conf=0.25, defect_conf=0.48, min_mask_area_px=220),
            "desfase": ClassThresholdConfig(review_conf=0.25, defect_conf=0.45, min_mask_area_px=200),
            "remache_defectuoso": ClassThresholdConfig(review_conf=0.22, defect_conf=0.45, min_mask_area_px=120),
        },
    )
)

app.include_router(create_inspection_router(pc12_service, prefix="/api/v1/pc12"))
```

O pruébalo de forma independiente con `uvicorn`:
```powershell
$env:PC12_MODEL_PATH = ".\runs\segment\pc12_inyeccion_yolov8s_seg\weights\best.onnx"
uvicorn inference_service:app --host 0.0.0.0 --port 8000
```
