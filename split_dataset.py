"""Fase 3 - Split estratificado 70/15/15 (Train/Val/Test) para YOLOv8 Segmentation.

Características clave:
- Divide el dataset etiquetado (polígonos YOLO-Seg) + imágenes background (`OK`,
  con `.txt` vacío) en 70% Train, 15% Val y 15% Test.
- Estratificación consciente de clases minoritarias (asigna a cada imagen la
  clase de defecto menos frecuente presente en sus polígonos, o `background_ok`
  si su `.txt` está vacío).
- Soporte opcional de agrupación por pieza (`--piece-map`) para garantizar que
  múltiples fotos del mismo machete caigan SIEMPRE en el mismo split y evitar
  data leakage.
- NO aplica data augmentation ni modifica las imágenes originales.
- Genera automáticamente `data.yaml` listo para Ultralytics `yolov8s-seg`.

Uso:
    python split_dataset.py --labeled-dir ./export_roboflow --background-dir ./para_etiquetar/background_ok
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import random
import shutil
import sys
from typing import Any

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DEFAULT_CLASS_NAMES = [
    "mal_desbarbado",
    "abolladura_mal_inyectado",
    "desfase",
    "remache_defectuoso",
]


def load_class_names(labeled_dir: Path, classes_file: Path | None) -> list[str]:
    """Detecta nombres de clases desde data.yaml exportado o classes.txt (nunca incluye OK)."""
    if classes_file and classes_file.is_file():
        names = [line.strip() for line in classes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if names:
            return names

    for candidate_yaml in (labeled_dir / "data.yaml", labeled_dir / "dataset.yaml"):
        if candidate_yaml.is_file():
            raw = yaml.safe_load(candidate_yaml.read_text(encoding="utf-8")) or {}
            names = raw.get("names")
            if isinstance(names, list) and names:
                return [str(n) for n in names]
            if isinstance(names, dict) and names:
                return [str(names[k]) for k in sorted(names.keys(), key=int)]

    candidate_txt = labeled_dir / "classes.txt"
    if candidate_txt.is_file():
        names = [line.strip() for line in candidate_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        if names:
            return names

    return list(DEFAULT_CLASS_NAMES)


def load_piece_map(piece_map_csv: Path | None) -> dict[str, str]:
    """Carga mapeo opcional imagen -> piece_id para agrupar fotos de una misma pieza."""
    if not piece_map_csv or not piece_map_csv.is_file():
        return {}
    mapping: dict[str, str] = {}
    with piece_map_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pid = (row.get("piece_id") or "").strip()
            if not pid:
                continue
            for col in ("archivo_salida", "imagen", "ruta_origen", "ruta_imagen", "filename"):
                val = (row.get(col) or "").strip()
                if val:
                    mapping[val.replace("\\", "/")] = pid
                    mapping[Path(val).name] = pid
    return mapping


def parse_yolo_seg_classes(label_path: Path | None) -> set[int]:
    """Extrae los IDs de clase presentes en un archivo de polígonos YOLO-Seg."""
    if label_path is None or not label_path.is_file():
        return set()
    classes: set[int] = set()
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        try:
            cls_id = int(float(parts[0]))
            classes.add(cls_id)
        except ValueError:
            continue
    return classes


def find_label_for_image(img_path: Path, root: Path) -> Path | None:
    """Busca el archivo .txt correspondiente en estructuras estándar de Roboflow/CVAT/YOLO."""
    stem = img_path.stem
    # 1. Misma carpeta (CVAT / estructura plana)
    direct = img_path.with_suffix(".txt")
    if direct.is_file():
        return direct
    # 2. Carpeta paralela `labels/` reemplazando `images/`
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            lbl_parts = parts[:i] + ["labels"] + parts[i + 1 :]
            cand = Path(*lbl_parts).with_suffix(".txt")
            if cand.is_file():
                return cand
            break
    # 3. `root/labels/<stem>.txt`
    cand_root = root / "labels" / f"{stem}.txt"
    if cand_root.is_file():
        return cand_root
    return None


def collect_samples(
    labeled_dir: Path,
    background_dir: Path | None,
    piece_map: dict[str, str],
) -> list[dict[str, Any]]:
    """Reúne muestras etiquetadas y (opcionalmente) imágenes background OK."""
    samples: list[dict[str, Any]] = []
    seen_stems: set[str] = set()

    # Recolectar imágenes del directorio etiquetado
    for img_path in sorted(labeled_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_path = find_label_for_image(img_path, labeled_dir)
        classes = parse_yolo_seg_classes(lbl_path)
        rel = img_path.relative_to(labeled_dir).as_posix()
        piece_id = piece_map.get(rel) or piece_map.get(img_path.name) or f"auto_{img_path.stem}"
        seen_stems.add(img_path.stem.lower())
        samples.append(
            {
                "img_path": img_path,
                "lbl_path": lbl_path,
                "classes": classes,
                "piece_id": piece_id,
                "source": "labeled",
            }
        )

    # Recolectar imágenes background OK externas (si no fueron incluidas en el export)
    if background_dir and background_dir.is_dir():
        bg_img_root = background_dir / "images" if (background_dir / "images").is_dir() else background_dir
        for img_path in sorted(bg_img_root.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if img_path.stem.lower() in seen_stems:
                continue
            lbl_path = find_label_for_image(img_path, background_dir)
            rel = img_path.relative_to(bg_img_root).as_posix()
            piece_id = piece_map.get(rel) or piece_map.get(img_path.name) or f"bg_{img_path.stem}"
            seen_stems.add(img_path.stem.lower())
            samples.append(
                {
                    "img_path": img_path,
                    "lbl_path": lbl_path,
                    "classes": set(),
                    "piece_id": piece_id,
                    "source": "background_ok",
                }
            )

    return samples


def stratified_grouped_split(
    samples: list[dict[str, Any]],
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """Split estratificado y agrupado por `piece_id` preservando proporciones 70/15/15 por clase."""
    train_r, val_r, test_r = ratios
    if abs((train_r + val_r + test_r) - 1.0) > 1e-6:
        raise ValueError(f"Los ratios deben sumar 1.0, recibido: {ratios}")

    # Contar frecuencia global de cada clase para priorizar clases minoritarias
    class_freq: Counter[str] = Counter()
    for s in samples:
        if not s["classes"]:
            class_freq["background_ok"] += 1
        else:
            for c in s["classes"]:
                class_freq[str(c)] += 1

    # Agrupar muestras por piece_id (si no hay mapeo, cada imagen es su propio grupo)
    groups_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in samples:
        groups_map[s["piece_id"]].append(s)

    # Asignar a cada grupo el estrato de su clase más rara
    strata_to_groups: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for pid, grp in groups_map.items():
        grp_classes = set()
        for s in grp:
            grp_classes.update(s["classes"])
        if not grp_classes:
            stratum = "background_ok"
        else:
            stratum = min((str(c) for c in grp_classes), key=lambda k: class_freq[k])
        strata_to_groups[stratum].append(grp)

    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    # Ordenar estratos de menor a mayor frecuencia para asignar clases raras con prioridad
    for stratum in sorted(strata_to_groups.keys(), key=lambda k: class_freq[k]):
        grps = strata_to_groups[stratum]
        rng.shuffle(grps)
        # Ordenar grupos más grandes primero dentro del estrato (manteniendo desempate aleatorio)
        grps.sort(key=len, reverse=True)

        total_in_stratum = sum(len(g) for g in grps)
        target = {
            "train": total_in_stratum * train_r,
            "val": total_in_stratum * val_r,
            "test": total_in_stratum * test_r,
        }
        cur = {"train": 0, "val": 0, "test": 0}

        for grp in grps:
            # Elegir el split con mayor déficit relativo respecto a su cuota en este estrato
            def deficit_score(sp: str) -> tuple[float, float]:
                if target[sp] <= 0:
                    return (-1e9, 0.0)
                return ((target[sp] - cur[sp]) / target[sp], target[sp] - cur[sp])

            chosen = max(("train", "val", "test"), key=deficit_score)
            splits[chosen].extend(grp)
            cur[chosen] += len(grp)

    return splits


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Divide el dataset etiquetado YOLO-Seg en 70/15/15 estratificado y genera data.yaml."
    )
    parser.add_argument(
        "--labeled-dir",
        type=Path,
        required=True,
        help="Carpeta descargada de Roboflow/CVAT en formato YOLOv8 Segmentation.",
    )
    parser.add_argument(
        "--background-dir",
        type=Path,
        default=None,
        help="Carpeta opcional `para_etiquetar/background_ok` si las fotos OK no se subieron a Roboflow/CVAT.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=base_dir / "dataset_yolo",
        help="Carpeta destino del split YOLO (por defecto: ./dataset_yolo)",
    )
    parser.add_argument(
        "--piece-map",
        type=Path,
        default=None,
        help="CSV opcional con columna `piece_id` para agrupar fotos de una misma pieza y evitar data leakage.",
    )
    parser.add_argument(
        "--classes-file",
        type=Path,
        default=None,
        help="Archivo opcional `classes.txt` si el export no trae `data.yaml`.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limpiar-destino",
        action="store_true",
        help="Borra la carpeta destino antes de generar el nuevo split.",
    )
    args = parser.parse_args()

    labeled_dir = args.labeled_dir.resolve()
    bg_dir = args.background_dir.resolve() if args.background_dir else None
    out_dir = args.output.resolve()

    if not labeled_dir.is_dir():
        print(f"ERROR: No existe --labeled-dir: {labeled_dir}", file=sys.stderr)
        return 1

    class_names = load_class_names(labeled_dir, args.classes_file)
    piece_map = load_piece_map(args.piece_map)
    samples = collect_samples(labeled_dir, bg_dir, piece_map)

    if not samples:
        print("ERROR: No se encontraron imágenes en las carpetas proporcionadas.", file=sys.stderr)
        return 1

    # Validar que los IDs de clase existan en class_names
    max_cls = max((max(s["classes"]) for s in samples if s["classes"]), default=-1)
    if max_cls >= len(class_names):
        for extra_id in range(len(class_names), max_cls + 1):
            class_names.append(f"clase_{extra_id}")

    splits = stratified_grouped_split(
        samples,
        ratios=(args.train_ratio, args.val_ratio, args.test_ratio),
        seed=args.seed,
    )

    # Verificar cero fuga de piece_id entre splits
    piece_sets = {sp: {s["piece_id"] for s in items} for sp, items in splits.items()}
    assert not (piece_sets["train"] & piece_sets["val"]), "Data leakage detectado entre train y val!"
    assert not (piece_sets["train"] & piece_sets["test"]), "Data leakage detectado entre train y test!"
    assert not (piece_sets["val"] & piece_sets["test"]), "Data leakage detectado entre val y test!"

    if args.limpiar_destino and out_dir.exists():
        shutil.rmtree(out_dir)

    for sp in ("train", "val", "test"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

        used_names: set[str] = set()
        for s in splits[sp]:
            img_path: Path = s["img_path"]
            lbl_path: Path | None = s["lbl_path"]

            out_name = img_path.name
            if out_name.lower() in used_names:
                idx = 2
                while f"{img_path.stem}_{idx}{img_path.suffix}".lower() in used_names:
                    idx += 1
                out_name = f"{img_path.stem}_{idx}{img_path.suffix}"
            used_names.add(out_name.lower())

            dst_img = out_dir / "images" / sp / out_name
            dst_lbl = out_dir / "labels" / sp / f"{Path(out_name).stem}.txt"
            shutil.copy2(img_path, dst_img)
            if lbl_path and lbl_path.is_file():
                shutil.copy2(lbl_path, dst_lbl)
            else:
                dst_lbl.write_text("", encoding="utf-8")

    # Generar data.yaml (formato Ultralytics YOLOv8-Seg)
    data_yaml = {
        "path": str(out_dir.as_posix()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_names),
        "names": {i: name for i, name in enumerate(class_names)},
    }
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # Reporte de distribución final
    print("=== Split 70/15/15 completado (sin augmentation previa) ===")
    print(f"Dataset salida : {out_dir}")
    print(f"Archivo YAML   : {yaml_path}")
    print(f"Agrupación IDs : {'ACTIVA (' + str(len(piece_map)) + ' entradas)' if piece_map else 'Por imagen individual'}")
    print(f"\n{'Split':<8} | {'Imágenes':>8} | {'OK (bg)':>8} | {'Con defecto':>11} | Distribución por clase (instancias/img)")
    print("-" * 98)

    for sp in ("train", "val", "test"):
        items = splits[sp]
        bg_cnt = sum(1 for s in items if not s["classes"])
        def_cnt = len(items) - bg_cnt
        cls_cnt = Counter()
        for s in items:
            for c in s["classes"]:
                cls_cnt[class_names[c]] += 1
        dist_str = ", ".join(f"{name}: {cls_cnt[name]}" for name in class_names)
        print(f"{sp:<8} | {len(items):>8} | {bg_cnt:>8} | {def_cnt:>11} | {dist_str}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
