"""Fase 3 - Entrenamiento YOLOv8s-seg con aumentación segura on-the-fly y exportación ONNX.

REGLAS IMPLEMENTADAS:
- Usa Ultralytics `yolov8s-seg.pt`.
- `imgsz=640` por defecto (configurable con `--imgsz 800` para pruebas de detalle fino).
- Aumentación on-the-fly únicamente durante Train sin deformaciones geométricas:
    mosaic=1.0, scale=0.5, fliplr=0.5, hsv_v=0.15, degrees=5.0,
    perspective=0.0, shear=0.0, close_mosaic=15
- Exporta automáticamente el mejor modelo (`best.pt`) a formato **ONNX** para
  inferencia rápida en CPU/laptop y guarda un `model_info.json` con metadatos.

Uso:
    python train_yolo.py --data ./dataset_yolo/data.yaml
    python train_yolo.py --data ./dataset_yolo/data.yaml --imgsz 800 --epochs 120
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import yaml


def _install_onedrive_write_retry(max_retries: int = 8, delay_s: float = 1.5) -> None:
    """Evita PermissionError transitorio de OneDrive al sobrescribir last.pt/best.pt."""
    orig_write_bytes = Path.write_bytes

    def _safe_write_bytes(self: Path, data):  # type: ignore[override]
        for attempt in range(1, max_retries + 1):
            try:
                return orig_write_bytes(self, data)
            except PermissionError:
                if attempt == max_retries:
                    raise
                time.sleep(delay_s * attempt)

    Path.write_bytes = _safe_write_bytes  # type: ignore[method-assign]


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Entrena YOLOv8s-seg para inspección PC12 Inyectado y exporta best.pt a ONNX."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=base_dir / "dataset_yolo" / "data.yaml",
        help="Ruta al archivo data.yaml generado por split_dataset.py",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolov8s-seg.pt",
        help="Pesos base preentrenados (por defecto: yolov8s-seg.pt)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Resolución de entrada (640 por defecto; prueba 800 para defectos finos)",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Épocas máximas (defecto: 100)")
    parser.add_argument("--batch", type=int, default=16, help="Tamaño de batch (defecto: 16; usa -1 para auto)")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience (defecto: 25)")
    parser.add_argument("--device", type=str, default="", help="Dispositivo ('', '0', 'cpu')")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers (defecto: 4)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=Path, default=base_dir / "runs" / "segment")
    parser.add_argument("--name", type=str, default="pc12_inyeccion_yolov8s_seg")
    parser.add_argument("--opset", type=int, default=12, help="Versión opset ONNX (defecto: 12)")
    parser.add_argument("--no-export", action="store_true", help="Omitir exportación automática a ONNX")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reanuda entrenamiento desde --weights (ej. .../weights/last.pt).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida configuración y data.yaml sin iniciar el entrenamiento.",
    )
    args = parser.parse_args()

    data_yaml = args.data.resolve()
    if not data_yaml.is_file():
        print(f"ERROR: No existe data.yaml en: {data_yaml}", file=sys.stderr)
        print("Ejecuta primero `split_dataset.py` después de etiquetar tus imágenes.", file=sys.stderr)
        return 1

    yaml_content = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = yaml_content.get("names", {})

    # Hiperparámetros de aumentación seguros (estrictamente sin deformación geométrica)
    train_kwargs = {
        "data": str(data_yaml),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "patience": args.patience,
        "workers": args.workers,
        "seed": args.seed,
        "project": str(args.project.resolve()),
        "name": args.name,
        "exist_ok": False,
        # Aumentación on-the-fly SOLO en Train (nunca antes del split)
        "mosaic": 1.0,
        "scale": 0.5,
        "fliplr": 0.5,
        "flipud": 0.0,
        "hsv_h": 0.015,
        "hsv_s": 0.3,
        "hsv_v": 0.15,
        "degrees": 5.0,
        "perspective": 0.0,  # ESTRICTO: prohibida deformación de perspectiva
        "shear": 0.0,        # ESTRICTO: prohibido cizallamiento
        "close_mosaic": 15,
        "overlap_mask": True,
        "retina_masks": True,
    }
    if args.device:
        train_kwargs["device"] = args.device

    print("=== Configuración de entrenamiento YOLOv8s-seg (PC12 Inyectado) ===")
    print(f"Weights    : {args.weights}")
    print(f"data.yaml  : {data_yaml}")
    print(f"Clases     : {names}")
    print(f"imgsz      : {args.imgsz} | epochs: {args.epochs} | batch: {args.batch}")
    print(
        "Augment    : mosaic=1.0, scale=0.5, fliplr=0.5, hsv_v=0.15, "
        "degrees=5.0, perspective=0.0, shear=0.0, close_mosaic=15"
    )

    if args.dry_run:
        print("\n[DRY-RUN] Validación exitosa. Listo para entrenar.")
        return 0

    from ultralytics import YOLO

    _install_onedrive_write_retry()
    model = YOLO(args.weights)
    if args.resume:
        results = model.train(resume=True)
    else:
        results = model.train(**train_kwargs)

    save_dir = Path(getattr(results, "save_dir", args.project / args.name))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        print(f"ERROR: No se encontró best.pt en {best_pt}", file=sys.stderr)
        return 1

    print(f"\nEntrenamiento finalizado. Mejor modelo PT: {best_pt}")

    onnx_path_str = None
    if not args.no_export:
        print(f"\nExportando {best_pt.name} a formato ONNX (imgsz={args.imgsz}, opset={args.opset})...")
        best_model = YOLO(str(best_pt))
        exported = best_model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=True,
            dynamic=False,
        )
        onnx_path_str = str(Path(exported).resolve())
        print(f"Modelo ONNX exportado exitosamente en: {onnx_path_str}")

    meta = {
        "weights_base": args.weights,
        "best_pt": str(best_pt.resolve()),
        "best_onnx": onnx_path_str,
        "imgsz": args.imgsz,
        "classes": names,
        "augmentation": {
            "mosaic": 1.0,
            "scale": 0.5,
            "fliplr": 0.5,
            "hsv_v": 0.15,
            "degrees": 5.0,
            "perspective": 0.0,
            "shear": 0.0,
            "close_mosaic": 15,
        },
    }
    meta_path = save_dir / "model_info.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Metadatos guardados en: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
