"""Build annotation-only Russian-majority detector train/dev data with replay."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha(content: bytes) -> str:
    """Return a stable content fingerprint."""
    return hashlib.sha256(content).hexdigest()


def fingerprints(image: np.ndarray, content: bytes) -> dict:
    """Group exact files, decoded pixels and exact coarse full-frame dHashes."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return {
        "source_file_sha256": sha(content),
        "pixel_sha256": sha(str(image.shape).encode() + image.tobytes()),
        "dhash64": np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex(),
    }


def keys(row: dict) -> set[str]:
    """Namespace fingerprints so incomparable representations cannot collide."""
    if "content_group" in row:
        return {"group:" + row["content_group"]}
    return {
        f"{key}:{row[key]}" for key in ("source_file_sha256", "pixel_sha256", "dhash64")
    }


def group_rows(rows: list[dict]) -> None:
    """Close file/pixel/dHash links transitively before enforcing split isolation."""
    parents = {}

    def find(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for row in rows:
        row.pop("content_group", None)
        values = sorted(keys(row))
        for value in values[1:]:
            a, b = find(values[0]), find(value)
            parents[max(a, b)] = min(a, b)
    for row in rows:
        row["content_group"] = find(min(keys(row)))


def select(
    candidates: list[dict], count: int, blocked: set[str]
) -> tuple[list[dict], Counter]:
    """Select deterministic unique frames, never using predictions or OCR text."""
    selected, reasons, used = [], Counter(), set(blocked)
    for row in sorted(
        candidates, key=lambda x: (x["source_file_sha256"], x["image_path"])
    ):
        if keys(row) & used:
            reasons["protected_or_duplicate"] += 1
            continue
        selected.append(row)
        used.update(keys(row))
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"insufficient isolated frames: {len(selected)} < {count}")
    return selected, reasons


def parse_yolo(text: str, width: int, height: int) -> list[dict]:
    """Retain every source YOLO box; the user identifies this dataset as Russia."""
    result = []
    for line in text.splitlines():
        values = list(map(float, line.split()))
        if len(values) != 5 or not np.isfinite(values).all():
            raise ValueError("invalid YOLO annotation")
        cls, x, y, w, h = values
        if (
            cls != 0
            or not 0 <= x <= 1
            or not 0 <= y <= 1
            or not 0 < w <= 1
            or not 0 < h <= 1
        ):
            raise ValueError("expected normalized single-class plate box")
        box = [
            (x - w / 2) * width,
            (y - h / 2) * height,
            (x + w / 2) * width,
            (y + h / 2) * height,
        ]
        if min(box[:2]) < -1 or box[2] > width + 1 or box[3] > height + 1:
            raise ValueError("box outside image")
        box = [
            max(0.0, box[0]),
            max(0.0, box[1]),
            min(float(width), box[2]),
            min(float(height), box[3]),
        ]
        result.append({"region": "cis", "bbox_xyxy": box})
    if not result:
        raise ValueError("empty plate annotation; review before adding negatives")
    return result


def run(args: argparse.Namespace) -> None:
    """Protect all old regression and AUTO.RIA test data before selecting training."""
    if args.output.exists():
        raise FileExistsError(args.output)
    cv2.setNumThreads(1)
    root = args.datasets_root.resolve()
    base = json.loads(args.base_manifest.read_text())["rows"]

    def read(path):
        content = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("unreadable full frame")
        return image, fingerprints(image, content)

    def original(row):
        image, hashes = read(root / row["image_path"])
        return {
            **row,
            **hashes,
            "stratum": row["region"],
            "targets": [{"region": row["region"], "bbox_xyxy": row["bbox_xyxy"]}],
        }

    def russian(item):
        split, path = item
        image, hashes = read(path)
        h, w = image.shape[:2]
        label = path.parent.parent / "labels" / (path.stem + ".txt")
        content = label.read_bytes()
        return {
            **hashes,
            "id": sha(path.relative_to(root).as_posix().encode()),
            "image_path": path.relative_to(root).as_posix(),
            "source_split": split,
            "split": {"train": "train", "val": "dev", "test": "regression_test"}[split],
            "region": "cis",
            "country": "Russia",
            "stratum": "ru",
            "width": w,
            "height": h,
            "label_sha256": sha(content),
            "targets": parse_yolo(content.decode(), w, h),
            "region_source": "user-confirmed Russian AUTO.RIA dataset; not predicted",
            "text_status": "not_annotated",
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        original_rows = list(pool.map(original, base))
        print("Replay indexed", len(original_rows), flush=True)
        items = []
        for split in ("test", "val", "train"):
            source = root / "AUTO.RIA" / split
            paths = sorted(
                p
                for p in (source / "images").iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
            )
            if {p.stem for p in paths} != {
                p.stem for p in (source / "labels").glob("*.txt")
            }:
                raise ValueError("source image/label stems differ")
            items.extend((split, p) for p in paths)
        ru = []
        if args.inventory:
            ru = json.loads(args.inventory.read_text())["rows"]
            if {r["image_path"] for r in ru} != {
                p.relative_to(root).as_posix() for _, p in items
            }:
                raise ValueError("cached inventory differs from source path inventory")
        else:
            for row in pool.map(russian, items):
                ru.append(row)
                if len(ru) % 2000 == 0:
                    print("AUTO.RIA indexed", len(ru), flush=True)
    group_rows(original_rows + ru)
    original_keys = set().union(*(keys(r) for r in original_rows))
    tests = [r for r in ru if r["source_split"] == "test"]
    blocked = original_keys | set().union(*(keys(r) for r in tests))
    train = [r for r in ru if r["source_split"] == "train"]
    dev = [r for r in ru if r["source_split"] == "val"]
    # Reject every member of a cross-source-split duplicate group on both sides.
    cross = set().union(*(keys(r) for r in train)) & set().union(
        *(keys(r) for r in dev)
    )
    blocked |= cross
    chosen_train, train_reasons = select(train, args.ru_train, blocked)
    chosen_dev, dev_reasons = select(
        dev, args.ru_dev, blocked | set().union(*(keys(r) for r in chosen_train))
    )
    original_splits = {}
    for row in original_rows:
        original_splits.setdefault(row["content_group"], set()).add(row["split"])
    original_cross = {g for g, splits in original_splits.items() if len(splits) > 1}
    replay = [
        r
        for r in original_rows
        if r["split"] in ("train", "dev") and r["content_group"] not in original_cross
    ]
    rows = replay + chosen_train + chosen_dev
    report = {
        "base_manifest_sha256": sha(args.base_manifest.read_bytes()),
        "cached_inventory_sha256": (
            sha(args.inventory.read_bytes()) if args.inventory else None
        ),
        "source_counts": dict(Counter(r["source_split"] for r in ru)),
        "selected_frames": {
            s: dict(Counter(r["stratum"] for r in rows if r["split"] == s))
            for s in ("train", "dev")
        },
        "selected_targets": {
            s: dict(
                Counter(
                    t["region"] for r in rows if r["split"] == s for t in r["targets"]
                )
            )
            for s in ("train", "dev")
        },
        "ru_rejections": {"train": train_reasons, "dev": dev_reasons},
        "cross_train_val_content_groups": len(cross),
        "replay_cross_split_groups_excluded": len(original_cross),
        "images_copied": 0,
        "selection": "source split, ascending file SHA-256/path; never predictions",
        "limitations": [
            "Country supplied by user at dataset level, not per-box manual audit.",
            "File/pixel/exact-dHash isolation is not vehicle-identity or near-duplicate certification.",
            "Historical pretrained model exposure remains unknown.",
        ],
    }
    args.output.mkdir(parents=True)
    for name, value in [
        ("train_dev.json", {"rows": rows}),
        ("russia_test.json", {"rows": tests}),
        ("inventory.json", {"rows": ru}),
    ]:
        path = args.output / name
        path.write_text(json.dumps(value, ensure_ascii=False) + "\n")
        report[name + "_sha256"] = sha(path.read_bytes())
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main() -> None:
    """Build a Russian-majority manifest without changing source datasets."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-manifest", "datasets-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--ru-train", type=int, default=6000)
    parser.add_argument("--ru-dev", type=int, default=600)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--inventory",
        type=Path,
        help="Reuse a freshly audited immutable source inventory",
    )
    args = parser.parse_args()
    if min(args.ru_train, args.ru_dev, args.workers) < 1:
        parser.error("positive counts required")
    run(args)


if __name__ == "__main__":
    main()
