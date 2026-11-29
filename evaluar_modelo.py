"""Fase 3 - Evaluación anti-sesgo y Error Analysis para YOLOv8s-seg (.pt / .onnx).

Calcula sobre el split seleccionado (`val` o `test`):
- mAP@50 y mAP@50-95 tanto para Box como para Mask (global y por clase).
- Precisión y Recall (Box y Mask).
- Latencia promedio, P50 y P95 en milisegundos (con calentamiento previo).
- Tasa de Falsos Positivos (FPR) específica sobre las imágenes `OK` (background
  con archivo `.txt` vacío).
- Tasa de Falsos Negativos (FNR) sobre imágenes con defecto real.

Además guarda en `errores_visuales/` todas las imágenes donde el modelo falló:
- `errores_visuales/falsos_positivos_ok/`        (OK marcadas erróneamente como defecto)
- `errores_visuales/falsos_negativos_defecto/`   (defectos reales no detectados)
- `errores_visuales/clase_confundida/`           (defecto detectado con clase incorrecta)

Uso:
    python evaluar_modelo.py --weights ./runs/segment/pc12_inyeccion_yolov8s_seg/weights/best.pt --data ./dataset_yolo/data.yaml --split test
    python evaluar_modelo.py --weights ./runs/segment/pc12_inyeccion_yolov8s_seg/weights/best.onnx --data ./dataset_yolo/data.yaml --split val --min-mask-area 120
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import cv2
import numpy as np
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_gt_polygons(label_path: Path, img_w: int, img_h: int) -> list[tuple[int, np.ndarray]]:
    """Lee polígonos YOLO-Seg normalizados y los convierte a coordenadas en píxeles."""
    if not label_path.is_file():
        return []
    polys: list[tuple[int, np.ndarray]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        try:
            cls_id = int(float(parts[0]))
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            continue
        if len(coords) % 2 != 0:
            coords = coords[:-1]
        pts = np.array(coords, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= img_w
        pts[:, 1] *= img_h
        polys.append((cls_id, pts.astype(np.int32)))
    return polys


def draw_error_overlay(
    img_bgr: np.ndarray,
    gt_polys: list[tuple[int, np.ndarray]],
    preds: list[dict[str, Any]],
    names: dict[int, str],
    banner_text: str,
) -> np.ndarray:
    """Dibuja GT en verde y predicciones en rojo/naranja para inspección visual rápida."""
    vis = img_bgr.copy()
    overlay = img_bgr.copy()

    # Ground truth en verde
    for cls_id, pts in gt_polys:
        cv2.fillPoly(overlay, [pts], (40, 200, 60))
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 230, 0), thickness=3)
        x, y = int(pts[0][0]), max(24, int(pts[0][1]) - 8)
        cv2.putText(
            vis,
            f"GT: {names.get(cls_id, str(cls_id))}",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    # Predicciones en rojo
    for pred in preds:
        pts = pred.get("polygon_np")
        if pts is not None and len(pts) >= 3:
            cv2.fillPoly(overlay, [pts], (30, 40, 235))
            cv2.polylines(vis, [pts], isClosed=True, color=(0, 0, 255), thickness=3)
        x1, y1, x2, y2 = [int(v) for v in pred["bbox"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 60, 255), 2)
        lbl = f"PRED: {pred['clase']} {pred['conf']:.2f} ({pred['area_px']}px)"
        cv2.putText(
            vis,
            lbl,
            (x1, max(26, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 80, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.addWeighted(overlay, 0.28, vis, 0.72, 0, vis)

    # Banner superior
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 48), (20, 20, 24), -1)
    cv2.putText(
        vis,
        banner_text,
        (14, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return vis


def resolve_split_dirs(data_yaml: Path, split: str) -> tuple[Path, Path, dict[int, str]]:
    raw = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    base = Path(raw.get("path", data_yaml.parent))
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()

    rel_img = raw.get(split)
    if not rel_img:
        raise ValueError(f"El archivo {data_yaml} no define la clave '{split}'.")

    img_dir = Path(rel_img)
    if not img_dir.is_absolute():
        img_dir = (base / img_dir).resolve()

    # Reemplazar segmento `images` por `labels`
    parts = list(img_dir.parts)
    lbl_dir = img_dir.parent / "labels" / img_dir.name
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            lbl_dir = Path(*(parts[:i] + ["labels"] + parts[i + 1 :]))
            break

    raw_names = raw.get("names", {})
    if isinstance(raw_names, list):
        names = {i: str(n) for i, n in enumerate(raw_names)}
    else:
        names = {int(k): str(v) for k, v in raw_names.items()}

    return img_dir, lbl_dir, names


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Evalúa modelo YOLOv8-Seg (.pt/.onnx), calcula FPR en imágenes OK y guarda errores visuales."
    )
    parser.add_argument("--weights", type=Path, required=True, help="Ruta al modelo best.pt o best.onnx")
    parser.add_argument("--data", type=Path, default=base_dir / "dataset_yolo" / "data.yaml")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25, help="Umbral de confianza para inferencia/FPR")
    parser.add_argument("--iou", type=float, default=0.50, help="Umbral NMS IoU")
    parser.add_argument(
        "--min-mask-area",
        type=int,
        default=0,
        help="Área mínima de máscara en píxeles para filtrar falsos positivos diminutos (0 = sin filtro)",
    )
    parser.add_argument("--device", type=str, default="", help="'', 'cpu', '0'")
    parser.add_argument("--errors-dir", type=Path, default=base_dir / "errores_visuales")
    parser.add_argument("--report-json", type=Path, default=base_dir / "evaluacion_reporte.json")
    parser.add_argument("--skip-val-api", action="store_true", help="Omitir model.val() y correr solo FPR/latencia.")
    args = parser.parse_args()

    weights_path = args.weights.resolve()
    data_yaml = args.data.resolve()

    if not weights_path.is_file():
        print(f"ERROR: No existe el modelo: {weights_path}", file=sys.stderr)
        return 1
    if not data_yaml.is_file():
        print(f"ERROR: No existe data.yaml: {data_yaml}", file=sys.stderr)
        return 1

    img_dir, lbl_dir, names = resolve_split_dirs(data_yaml, args.split)
    if not img_dir.is_dir():
        print(f"ERROR: No existe la carpeta de imágenes del split '{args.split}': {img_dir}", file=sys.stderr)
        return 1

    from ultralytics import YOLO

    model = YOLO(str(weights_path), task="segment")

    # 1. Métricas oficiales Box y Mask (mAP@50, mAP@50-95, Precisión, Recall)
    val_summary: dict[str, Any] = {}
    if not args.skip_val_api:
        print(f"Ejecutando evaluación oficial Ultralytics en split '{args.split}'...", flush=True)
        val_kwargs: dict[str, Any] = {
            "data": str(data_yaml),
            "split": args.split,
            "imgsz": args.imgsz,
            "iou": args.iou,
            "verbose": False,
        }
        if args.device:
            val_kwargs["device"] = args.device
        metrics = model.val(**val_kwargs)

        val_summary = {
            "box": {
                "precision": round(float(metrics.box.mp), 4),
                "recall": round(float(metrics.box.mr), 4),
                "mAP50": round(float(metrics.box.map50), 4),
                "mAP50_95": round(float(metrics.box.map), 4),
            },
            "mask": {
                "precision": round(float(metrics.seg.mp), 4),
                "recall": round(float(metrics.seg.mr), 4),
                "mAP50": round(float(metrics.seg.map50), 4),
                "mAP50_95": round(float(metrics.seg.map), 4),
            },
        }

    # 2. Evaluación anti-sesgo por imagen: FPR en OK, FNR en defectos, latencia y Error Analysis
    errors_root = args.errors_dir.resolve()
    if errors_root.exists():
        shutil.rmtree(errors_root)
    fp_dir = errors_root / "falsos_positivos_ok"
    fn_dir = errors_root / "falsos_negativos_defecto"
    cls_err_dir = errors_root / "clase_confundida"
    for d in (fp_dir, fn_dir, cls_err_dir):
        d.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        print(f"ERROR: No se encontraron imágenes en {img_dir}", file=sys.stderr)
        return 1

    # Calentamiento (warmup) para medir latencia real
    warmup_img = cv2.imread(str(image_paths[0]))
    predict_kwargs: dict[str, Any] = {
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "verbose": False,
        "retina_masks": True,
    }
    if args.device:
        predict_kwargs["device"] = args.device
    for _ in range(min(3, len(image_paths))):
        model.predict(warmup_img, **predict_kwargs)

    latencies_ms: list[float] = []
    ok_total = 0
    ok_fp = 0
    def_total = 0
    def_fn = 0
    def_cls_mismatch = 0
    error_records: list[dict[str, Any]] = []

    for img_path in image_paths:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_h, img_w = img_bgr.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        gt_polys = parse_gt_polygons(lbl_path, img_w, img_h)
        gt_classes = {cls_id for cls_id, _ in gt_polys}

        t0 = time.perf_counter()
        res_list = model.predict(img_bgr, **predict_kwargs)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        res = res_list[0]
        preds: list[dict[str, Any]] = []

        if res.boxes is not None and len(res.boxes) > 0:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            masks_xy = res.masks.xy if res.masks is not None else [None] * len(boxes_xyxy)

            for i in range(len(boxes_xyxy)):
                poly_np = None
                area_px = 0
                if masks_xy[i] is not None and len(masks_xy[i]) >= 3:
                    poly_np = np.asarray(masks_xy[i], dtype=np.int32)
                    area_px = int(round(cv2.contourArea(poly_np)))
                else:
                    x1, y1, x2, y2 = boxes_xyxy[i]
                    area_px = int(round(max(0.0, x2 - x1) * max(0.0, y2 - y1)))

                if args.min_mask_area > 0 and area_px < args.min_mask_area:
                    continue

                cid = int(cls_ids[i])
                preds.append(
                    {
                        "cls_id": cid,
                        "clase": names.get(cid, str(cid)),
                        "conf": float(confs[i]),
                        "area_px": area_px,
                        "bbox": boxes_xyxy[i].tolist(),
                        "polygon_np": poly_np,
                    }
                )

        pred_classes = {p["cls_id"] for p in preds}

        if not gt_classes:
            # Imagen OK (background)
            ok_total += 1
            if preds:
                ok_fp += 1
                vis = draw_error_overlay(
                    img_bgr,
                    gt_polys=[],
                    preds=preds,
                    names=names,
                    banner_text=f"FALSO POSITIVO en OK | {img_path.name} ({len(preds)} det)",
                )
                cv2.imwrite(str(fp_dir / img_path.name), vis)
                error_records.append(
                    {
                        "imagen": img_path.name,
                        "tipo_error": "falso_positivo_ok",
                        "gt": [],
                        "pred": [p["clase"] for p in preds],
                    }
                )
        else:
            # Imagen con defecto real
            def_total += 1
            if not preds:
                def_fn += 1
                vis = draw_error_overlay(
                    img_bgr,
                    gt_polys=gt_polys,
                    preds=[],
                    names=names,
                    banner_text=f"FALSO NEGATIVO (defecto omitido) | {img_path.name}",
                )
                cv2.imwrite(str(fn_dir / img_path.name), vis)
                error_records.append(
                    {
                        "imagen": img_path.name,
                        "tipo_error": "falso_negativo_defecto",
                        "gt": [names.get(c, str(c)) for c in sorted(gt_classes)],
                        "pred": [],
                    }
                )
            elif not (gt_classes & pred_classes):
                def_cls_mismatch += 1
                vis = draw_error_overlay(
                    img_bgr,
                    gt_polys=gt_polys,
                    preds=preds,
                    names=names,
                    banner_text=f"CLASE CONFUNDIDA | {img_path.name}",
                )
                cv2.imwrite(str(cls_err_dir / img_path.name), vis)
                error_records.append(
                    {
                        "imagen": img_path.name,
                        "tipo_error": "clase_confundida",
                        "gt": [names.get(c, str(c)) for c in sorted(gt_classes)],
                        "pred": [p["clase"] for p in preds],
                    }
                )

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    fpr_ok = (ok_fp / ok_total) if ok_total else 0.0
    fnr_def = (def_fn / def_total) if def_total else 0.0

    report = {
        "weights": str(weights_path),
        "data_yaml": str(data_yaml),
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "min_mask_area_px": args.min_mask_area,
        "metrics_ultralytics": val_summary,
        "latency_ms": {
            "mean": round(float(lat_arr.mean()), 2),
            "p50": round(float(np.percentile(lat_arr, 50)), 2),
            "p95": round(float(np.percentile(lat_arr, 95)), 2),
        },
        "anti_bias_image_level": {
            "ok_total": ok_total,
            "ok_false_positives": ok_fp,
            "fpr_ok": round(fpr_ok, 4),
            "fpr_ok_pct": round(fpr_ok * 100, 2),
            "defecto_total": def_total,
            "defecto_false_negatives": def_fn,
            "fnr_defecto_pct": round(fnr_def * 100, 2),
            "clase_confundida": def_cls_mismatch,
        },
        "errores_visuales_dir": str(errors_root),
        "errores_detalle": error_records,
    }

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== REPORTE DE EVALUACIÓN ({args.split.upper()}) ===")
    if val_summary:
        b = val_summary["box"]
        m = val_summary["mask"]
        print(f"Box  | P={b['precision']:.4f} | R={b['recall']:.4f} | mAP@50={b['mAP50']:.4f} | mAP@50-95={b['mAP50_95']:.4f}")
        print(f"Mask | P={m['precision']:.4f} | R={m['recall']:.4f} | mAP@50={m['mAP50']:.4f} | mAP@50-95={m['mAP50_95']:.4f}")
    print(
        f"Latencia promedio: {report['latency_ms']['mean']:.2f} ms "
        f"(P50: {report['latency_ms']['p50']:.2f} ms | P95: {report['latency_ms']['p95']:.2f} ms)"
    )
    print(f"FPR sobre imágenes OK       : {ok_fp}/{ok_total} ({fpr_ok * 100:.2f}%)")
    print(f"FNR sobre imágenes defecto  : {def_fn}/{def_total} ({fnr_def * 100:.2f}%)")
    print(f"Defectos clase confundida   : {def_cls_mismatch}")
    print(f"Errores visuales guardados  : {errors_root}")
    print(f"Reporte JSON guardado en    : {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
