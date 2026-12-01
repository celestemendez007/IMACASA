"""Genera ui/demo-data.js: resultados reales del modelo sobre las imágenes de pruebas/
para el "modo demo" de la interfaz (útil sin servidor, por ejemplo en una copia publicada).

Uso (desde la raíz del repositorio, con el entorno de requirements.txt):
    python ui/tools/generar_demo.py
"""
from __future__ import annotations

import base64
import json
import sys
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageOps  # noqa: E402

import api  # noqa: E402  (carga el modelo igual que el servicio)

SAMPLES = ["IMG_2870.jpeg", "IMG_2754.jpeg", "IMG_2677.jpeg", "IMG_2255.HEIC", "IMG_2282.HEIC", "IMG_5316.HEIC"]


def jpeg_data_url(raw: bytes, max_side: int, quality: int) -> str:
    with Image.open(BytesIO(raw)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    results = {}
    for name in SAMPLES:
        path = ROOT / "pruebas" / name
        if not path.is_file():
            print(f"[omitida] {name}")
            continue
        raw = path.read_bytes()
        response = api.to_contract(api.service.inspect_bytes(raw).model_dump())
        results[name] = {
            "response": response,
            "preview": jpeg_data_url(raw, 1100, 78),
            "thumb": jpeg_data_url(raw, 240, 70),
        }
        print(f"{name}: {response['status']} {response['primary_label']} {response['confidence']}")

    payload = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "model": api.service.model_path.name,
        "results": results,
    }
    out = ROOT / "ui" / "demo-data.js"
    out.write_text("window.VISIA_DEMO = " + json.dumps(payload, ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"Escrito {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
