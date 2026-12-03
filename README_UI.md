# VisIA · Interfaz web y API (Entrega 2)

Interfaz de inspección para IMACASA, estación **PC12 Inyectado**, Equipo Camisas.
Usa el modelo del repositorio (`weights/best_pc12_800.onnx`) a través de `inference_service.py`.

## Archivos nuevos

| Archivo | Qué hace |
| :--- | :--- |
| `api.py` | FastAPI con el contrato de la Entrega 2: `GET /health`, `GET /info` y `POST /predict` con Basic Auth. Sirve la interfaz en `/` y las fotos de `pruebas/` en `/samples`. |
| `ui/index.html`, `ui/styles.css`, `ui/app.js` | Interfaz web (HTML, CSS y JavaScript sin dependencias ni compilación). |
| `ui/demo-data.js` | Resultados precalculados del modelo sobre `pruebas/` para el modo demo (sin servidor). |
| `ui/tools/generar_demo.py` | Regenera `ui/demo-data.js` con el servicio real. |

## Cómo correrlo

```bash
pip install -r requirements.txt
export AUTH_USER=imacasa AUTH_PASS=Camisas2026   # Windows: $env:AUTH_USER="imacasa"; $env:AUTH_PASS="Camisas2026"
uvicorn api:app --host 0.0.0.0 --port 8000
```

Abrir `http://localhost:8000` (o la URL del túnel) e iniciar sesión con esas credenciales.
En Docker, el comando del contenedor debe ser `uvicorn api:app --host 0.0.0.0 --port 8000`.

Pruebas del profesor:

```bash
curl -i https://<url>/health                                          # 200
curl -i https://<url>/info                                            # 401
curl -i -u imacasa:Camisas2026 https://<url>/info                     # 200 + JSON
curl -i -u imacasa:Camisas2026 -F "file=@pruebas/IMG_2870.jpeg" https://<url>/predict
```

## Respuesta de `/predict` (modo c)

Cumple el contrato y agrega campos extra que la interfaz usa:

```json
{
  "verdict": "DEFECTO",
  "confidence": 0.9146,
  "mode": "c",
  "detections": [
    { "bbox": [x, y, w, h], "score": 0.9146, "label": "mal_desbarbado",
      "status": "DEFECTO", "area_px": 87360, "polygon": [[x, y], ...] }
  ],
  "image_size": [3024, 4032],
  "inference_ms": 318.4,
  "status": "DEFECTO",
  "primary_label": "mal_desbarbado",
  "discarded_small_masks": 0,
  "station": "PC12",
  "model": "best_pc12_800.onnx"
}
```

- `status` conserva los 3 estados del servicio: `OK`, `POR_REVISAR`, `DEFECTO`.
- `verdict` es binario como pide el contrato. **Por revisar se reporta como `DEFECTO`** (la pieza no se aprueba sola). Se cambia con `VISIA_REVIEW_AS=OK`.
- En un veredicto `OK`, `confidence` = 1 − score máximo de cualquier candidato del modelo.
- `?preview=true` agrega un JPEG reducido de la imagen. La interfaz lo pide para fotos HEIC, que Chrome no puede mostrar.

## Qué hace la interfaz

- **Login** contra `/info` (Basic Auth real, no simulado). Indica si el servicio está en línea.
- **Inspeccionar**: subir foto, tomar foto (tablet) o usar las imágenes de `pruebas/`. Muestra máscara, caja y etiqueta de cada defecto, veredicto, confianza, latencia y el JSON de `/predict`.
- **Revisión de QA**: confirmar las piezas “Por revisar” o corregir el veredicto (humano en el bucle para reentrenar).
- **Historial** con filtros por estación, fecha, defecto y resultado, y exportación a CSV. Se guarda en el navegador.
- **Estaciones**: PC12 conectada; PC08 y PC10 planificadas con el mismo contrato.
- **Modelo y servicio**: estado, endpoints con comandos `curl`, métricas y limitaciones del modelo.
- **Modo demo**: funciona sin servidor con los resultados de `ui/demo-data.js`.

El `demo-data.js` incluido se generó fuera del entorno del equipo con una réplica en onnxruntime del postproceso. Para que el modo demo muestre exactamente lo que da el servicio, regenérenlo:

```bash
python ui/tools/generar_demo.py
```
