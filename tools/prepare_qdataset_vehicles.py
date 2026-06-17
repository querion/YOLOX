#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""Prepare Qdataset_vehicles from NOI and DETRAC COCO sources."""

from pycocotools.coco import COCO

import argparse
import json
import math
import shutil
import warnings
from collections import Counter
from pathlib import Path
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit

TARGET_CATEGORIES = {
    "car": 0,
    "bus": 1,
    "truck": 2,
    "van": 3,
}

NOI_MAPPING = {
    "car": "car",
    "car_ahead": "car",
    "bus": "bus",
    "truck": "truck",
}

DETRAC_MAPPING = {
    "car": "car",
    "bus": "truck",
    "van": "bus",
    "truck": "van",
}

EXTRA_SOURCE_CONFIGS = {
    "augmented-truck.v1i.coco": {
        "mapping": {
            "truck": "truck",
        },
        "splits": ["train", "valid", "test"],
    },
    "vehicle.v1i.coco": {
        "mapping": {
            "car": "car",
            "Bus": "bus",
            "truck": "truck",
        },
        "splits": ["train", "valid", "test"],
    },
    "vehicle.v1i.coco(1)": {
        "mapping": {
            "Car": "car",
            "Bus": "bus",
            "Truck": "truck",
        },
        "splits": ["train", "valid", "test"],
    },
    "Traffic_Classification_2023.v3i.coco": {
        "mapping": {
            "car": "car",
            "truck": "truck",
            "van": "van",
        },
        "splits": ["train", "valid", "test"],
    },
    "Vehicle type.v4i.coco": {
        "mapping": {
            "bus": "bus",
            "cars": "car",
            "truck": "truck",
            "van": "van",
        },
        "splits": ["train", "valid", "test"],
    },
    "Vehicles.v2i.coco": {
        "mapping": {
            "bus": "bus",
            "car": "car",
            "truck": "truck",
            "van": "van",
        },
        "splits": ["train", "valid", "test"],
    },
}


EXTRA_SPLIT_NAME_MAP = {
    "train": "train",
    "valid": "val",
    "test": "test",
}


def load_extra_source_split(source_dir):
    """Load an extra COCO source preserving its train/valid/test splits.

    Returns a tuple ``(pools, skip_counts)`` where ``pools`` is a dict mapping
    output split names ('train', 'val', 'test') to ``(images, annotations)``
    tuples, and ``skip_counts`` aggregates skipped annotation reasons for all
    loaded splits.
    """
    source_dir = Path(source_dir)
    config = EXTRA_SOURCE_CONFIGS.get(source_dir.name)
    if config is None:
        known = ", ".join(sorted(EXTRA_SOURCE_CONFIGS.keys()))
        warnings.warn(
            f"Unknown extra source '{source_dir.name}'. "
            f"Known sources: {known}",
            UserWarning,
            stacklevel=2,
        )
        return (
            {"train": ([], []), "val": ([], []), "test": ([], [])},
            {
                "unknown_source_category": 0,
                "unmapped_source_class": 0,
                "unknown_target_class": 0,
            },
        )

    mapping = config["mapping"]
    result = {"train": ([], []), "val": ([], []), "test": ([], [])}
    total_skip_counts = {
        "unknown_source_category": 0,
        "unmapped_source_class": 0,
        "unknown_target_class": 0,
    }

    for split in config["splits"]:
        split_dir = source_dir / split
        json_path = split_dir / "_annotations.coco.json"
        if not json_path.exists():
            warnings.warn(
                f"Missing {split} split for {source_dir.name}; skipping",
                UserWarning,
                stacklevel=2,
            )
            continue
        images, annotations, skip_counts = load_and_transform(json_path, split_dir, mapping)
        output_split = EXTRA_SPLIT_NAME_MAP[split]
        result_imgs, result_anns = result[output_split]
        result_imgs.extend(images)
        result_anns.extend(annotations)
        for key in total_skip_counts:
            total_skip_counts[key] += skip_counts[key]

    return {split: (imgs, anns) for split, (imgs, anns) in result.items()}, total_skip_counts


def remap_categories(annotations, source_id_to_name, source_to_target, name_to_target_id):
    """Remap source category IDs to target IDs according to mappings.

    Returns:
        tuple: (remapped_annotations, skip_counts) where ``skip_counts`` is a
        dict mapping reason strings to the number of skipped annotations.
    """
    remapped = []
    skip_counts = {
        "unknown_source_category": 0,
        "unmapped_source_class": 0,
        "unknown_target_class": 0,
    }
    for ann in annotations:
        source_name = source_id_to_name.get(ann["category_id"])
        if source_name is None:
            skip_counts["unknown_source_category"] += 1
            continue
        target_name = source_to_target.get(source_name)
        if target_name is None:
            skip_counts["unmapped_source_class"] += 1
            continue
        target_id = name_to_target_id.get(target_name)
        if target_id is None:
            skip_counts["unknown_target_class"] += 1
            continue
        new_ann = ann.copy()
        new_ann["category_id"] = target_id
        remapped.append(new_ann)
    return remapped, skip_counts


def filter_dataset(images, annotations):
    """Drop images with no remaining annotations."""
    image_ids_with_annotations = {ann["image_id"] for ann in annotations}
    kept_images = [img for img in images if img["id"] in image_ids_with_annotations]
    return kept_images, annotations


def dominant_class_split(images, annotations, train_frac=0.8, val_frac=0.1, seed=42):
    """Split images into train/val/test stratified by dominant category.

    Stratification is best-effort. If stratification is not feasible (e.g., a
    requested split is too small to contain at least one example of every class),
    the split falls back to a non-stratified ``ShuffleSplit`` and emits a
    ``UserWarning``.
    """
    if train_frac <= 0 or val_frac <= 0:
        raise ValueError("train_frac and val_frac must be positive")
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must be less than 1")

    image_id_to_anns = {}
    for ann in annotations:
        image_id_to_anns.setdefault(ann["image_id"], []).append(ann)

    labels = []
    for img in images:
        anns = image_id_to_anns.get(img["id"], [])
        if not anns:
            raise ValueError(
                "Found images without annotations; run filter_dataset before splitting"
            )
        counts = Counter(a["category_id"] for a in anns)
        # Counter.most_common uses Python's stable sort to break ties, so the
        # result is deterministic but not based on insertion order.
        labels.append(counts.most_common(1)[0][0])

    indices = list(range(len(images)))
    test_frac = 1.0 - train_frac - val_frac

    def _split(X, y, test_size):
        n = len(y)
        class_counts = Counter(y)
        n_classes = len(class_counts)
        if isinstance(test_size, float):
            n_test = max(1, int(math.ceil(n * test_size)))
        else:
            n_test = test_size
        n_train = n - n_test
        stratification_feasible = (
            n_classes > 0
            and min(class_counts.values()) >= 2
            and n_test >= n_classes
            and n_train >= n_classes
        )
        if stratification_feasible:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            return next(sss.split(X, y))
        warnings.warn(
            "Falling back to non-stratified split because stratification is not possible.",
            UserWarning,
            stacklevel=2,
        )
        ss = ShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(ss.split(X))

    # First split off test
    train_val_idx, test_idx = _split(indices, labels, test_frac)

    train_val_labels = [labels[i] for i in train_val_idx]
    val_relative_size = val_frac / (train_frac + val_frac)
    train_idx, val_idx = _split(train_val_idx, train_val_labels, val_relative_size)

    image_ids = [img["id"] for img in images]
    train_ids = [image_ids[train_val_idx[i]] for i in train_idx]
    val_ids = [image_ids[train_val_idx[i]] for i in val_idx]
    test_ids = [image_ids[i] for i in test_idx]
    return train_ids, val_ids, test_ids


def load_and_transform(json_path, image_root, source_to_target):
    """Load a source COCO dataset, remap categories, filter images.

    Returns image dicts with ``file_name`` resolved to an absolute path under
    ``image_root``.
    """
    image_root = Path(image_root)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    source_id_to_name = {c["id"]: c["name"] for c in data["categories"]}
    remapped, skip_counts = remap_categories(
        data["annotations"],
        source_id_to_name,
        source_to_target,
        TARGET_CATEGORIES,
    )
    images, annotations = filter_dataset(data["images"], remapped)
    images = [
        {**img, "file_name": str(image_root / img["file_name"])}
        for img in images
    ]
    return images, annotations, skip_counts


def load_source(path, source_to_target, source_name=None):
    """Load one or more COCO JSONs from a file or directory.

    If ``path`` is a directory, all ``_annotations.coco.json`` files found
    recursively are loaded and merged. Image and annotation IDs are offset so
    that the returned lists contain globally unique IDs within this source.
    Image paths are resolved relative to each JSON file's parent directory.

    Returns fresh dicts without mutating the dicts produced by
    ``load_and_transform``.
    """
    path = Path(path)
    if path.is_file():
        json_paths = [path]
    elif path.is_dir():
        json_paths = sorted(path.rglob("_annotations.coco.json"))
        if not json_paths:
            raise FileNotFoundError(
                f"No '_annotations.coco.json' files found under directory: {path}"
            )
    else:
        raise FileNotFoundError(f"Path does not exist: {path}")

    all_images = []
    all_annotations = []
    total_skip_counts = {
        "unknown_source_category": 0,
        "unmapped_source_class": 0,
        "unknown_target_class": 0,
    }
    for json_path in json_paths:
        images, annotations, skip_counts = load_and_transform(
            json_path, json_path.parent, source_to_target
        )
        if all_images:
            img_id_offset = max(img["id"] for img in all_images) + 1
            ann_id_offset = max(ann["id"] for ann in all_annotations) + 1
        else:
            img_id_offset = 0
            ann_id_offset = 0
        copied_images = []
        for img in images:
            new_img = {**img}
            new_img["id"] += img_id_offset
            copied_images.append(new_img)
        copied_annotations = []
        for ann in annotations:
            new_ann = {**ann}
            new_ann["id"] += ann_id_offset
            new_ann["image_id"] += img_id_offset
            copied_annotations.append(new_ann)
        all_images.extend(copied_images)
        all_annotations.extend(copied_annotations)
        for key in total_skip_counts:
            total_skip_counts[key] += skip_counts[key]

    total_skipped = sum(total_skip_counts.values())
    if total_skipped and source_name:
        parts = ", ".join(
            f"{key.replace('_', ' ')}: {count}"
            for key, count in total_skip_counts.items()
            if count
        )
        print(f"Source {source_name}: skipped {total_skipped} annotations ({parts})")
    return all_images, all_annotations


def renumber(images, annotations):
    """Renumber image and annotation IDs sequentially starting at 1.

    Returns new lists of dicts without mutating the inputs.
    """
    old_to_new_image_id = {img["id"]: i + 1 for i, img in enumerate(images)}

    new_images = []
    for i, img in enumerate(images):
        new_img = img.copy()
        new_img["id"] = old_to_new_image_id[img["id"]]
        new_images.append(new_img)

    new_annotations = []
    for i, ann in enumerate(annotations):
        new_ann = ann.copy()
        new_ann["id"] = i + 1
        new_ann["image_id"] = old_to_new_image_id[ann["image_id"]]
        new_annotations.append(new_ann)
    return new_images, new_annotations


def validate_split(json_path):
    """Load a split with pycocotools and verify categories and image files.

    Returns:
        tuple: (num_images, num_annotations).
    """
    json_path = Path(json_path)
    coco = COCO(str(json_path))

    expected_categories = {v: k for k, v in TARGET_CATEGORIES.items()}
    actual_ids = set(coco.cats.keys())
    expected_ids = set(expected_categories.keys())
    if actual_ids != expected_ids:
        raise ValueError(
            f"Category IDs in {json_path.name} do not match target categories: "
            f"expected {expected_ids}, got {actual_ids}"
        )
    for cat_id, cat in coco.cats.items():
        expected_name = expected_categories[cat_id]
        if cat["name"] != expected_name:
            raise ValueError(
                f"Category name mismatch in {json_path.name}: "
                f"expected '{expected_name}' for id {cat_id}, got '{cat['name']}'"
            )

    output_dir = json_path.parent.parent
    split_name = json_path.stem.replace("instances_", "")
    missing = []
    for img_id in coco.getImgIds():
        img = coco.loadImgs(img_id)[0]
        if not (output_dir / split_name / "images" / img["file_name"]).exists():
            missing.append(img["file_name"])
    if missing:
        raise FileNotFoundError(
            f"Missing images in {json_path.name}: {missing[:5]}"
            + (" ..." if len(missing) > 5 else "")
        )

    return len(coco.imgs), len(coco.anns)


def build_merged_split_dataset(output_dir, split_name, images, annotations, categories, use_symlink=False):
    """Write one split: copy images to split/images/ and COCO JSON to annotations/.

    Images that cannot be found on disk are dropped from the output JSON along
    with their annotations. Output image basenames are deduplicated so that
    overlapping source basenames do not silently overwrite each other. If
    symlink creation fails, falls back to copying.
    """
    output_dir = Path(output_dir)
    split_dir = output_dir / split_name
    image_dir = split_dir / "images"
    if image_dir.exists():
        if image_dir.is_symlink():
            image_dir.unlink()
        else:
            shutil.rmtree(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)

    kept_images = []
    kept_image_ids = set()
    missing_count = 0
    used_basenames = set()

    for img in images:
        src_path = Path(img["file_name"])
        if not src_path.exists():
            warnings.warn(f"Missing image, skipping: {src_path}", UserWarning, stacklevel=2)
            missing_count += 1
            continue

        basename = src_path.name
        unique_basename = basename
        counter = 1
        while unique_basename in used_basenames:
            stem = Path(basename).stem
            suffix = Path(basename).suffix
            unique_basename = f"{stem}_{counter}{suffix}"
            counter += 1
        used_basenames.add(unique_basename)
        dst_path = image_dir / unique_basename

        if use_symlink:
            try:
                dst_path.symlink_to(src_path)
            except OSError as exc:
                warnings.warn(
                    f"Symlink failed ({exc}); falling back to copy for {src_path.name}",
                    UserWarning,
                    stacklevel=2,
                )
                shutil.copy2(src_path, dst_path)
        else:
            shutil.copy2(src_path, dst_path)

        new_img = img.copy()
        new_img["file_name"] = unique_basename
        kept_images.append(new_img)
        kept_image_ids.add(img["id"])

    if missing_count:
        print(f"  {split_name}: skipped {missing_count} missing image(s)")

    output_annotations = [ann for ann in annotations if ann["image_id"] in kept_image_ids]
    output = {
        "info": {"description": f"Qdataset_vehicles {split_name} split", "version": "1.0"},
        "licenses": [{"id": 1, "name": "Unknown", "url": ""}],
        "categories": categories,
        "images": kept_images,
        "annotations": output_annotations,
    }
    ann_dir = output_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    json_path = ann_dir / f"instances_{split_name}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    return json_path, len(kept_images), len(output_annotations)


def _offset_ids(images, annotations, image_offset, annotation_offset):
    if image_offset == 0 and annotation_offset == 0:
        return images, annotations
    id_map = {img["id"]: img["id"] + image_offset for img in images}
    new_images = []
    for img in images:
        new_img = img.copy()
        new_img["id"] = id_map[img["id"]]
        new_images.append(new_img)
    new_annotations = []
    for ann in annotations:
        new_ann = ann.copy()
        new_ann["id"] = ann["id"] + annotation_offset
        new_ann["image_id"] = id_map[ann["image_id"]]
        new_annotations.append(new_ann)
    return new_images, new_annotations


def add_to_pool(split_pools, split, imgs, anns):
    pool_imgs, pool_anns = split_pools[split]
    image_offset = max((img["id"] for img in pool_imgs), default=0) + 1
    annotation_offset = max((ann["id"] for ann in pool_anns), default=0) + 1
    imgs, anns = _offset_ids(imgs, anns, image_offset, annotation_offset)
    pool_imgs.extend(imgs)
    pool_anns.extend(anns)


def main():
    parser = argparse.ArgumentParser(description="Prepare Qdataset_vehicles")
    parser.add_argument(
        "--noi",
        required=True,
        help="Path to NOI COCO JSON file or a Roboflow .coco directory with _annotations.coco.json files",
    )
    parser.add_argument(
        "--detrac",
        required=True,
        help="Path to DETRAC COCO JSON file or a Roboflow .coco directory with _annotations.coco.json files",
    )
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="Path to an extra COCO source directory (repeatable)",
    )
    parser.add_argument("--output", required=True, help="Output dataset root")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split")
    parser.add_argument("--dry-run", action="store_true", help="Validate without writing")
    parser.add_argument("--symlink", action="store_true", help="Symlink images instead of copy")
    args = parser.parse_args()

    noi_images, noi_anns = load_source(args.noi, NOI_MAPPING, source_name="NOI")
    detrac_images, detrac_anns = load_source(args.detrac, DETRAC_MAPPING, source_name="DETRAC")

    def _maybe_split(images, annotations):
        if not images:
            return [], [], []
        return dominant_class_split(images, annotations, seed=args.seed)

    # Renumber each source independently so split IDs are compact.
    noi_images, noi_anns = renumber(noi_images, noi_anns)
    detrac_images, detrac_anns = renumber(detrac_images, detrac_anns)

    noi_train_ids, noi_val_ids, noi_test_ids = _maybe_split(noi_images, noi_anns)
    detrac_train_ids, detrac_val_ids, detrac_test_ids = _maybe_split(detrac_images, detrac_anns)

    def select(images, annotations, ids):
        id_set = set(ids)
        imgs = [img for img in images if img["id"] in id_set]
        anns = [ann for ann in annotations if ann["image_id"] in id_set]
        return imgs, anns

    split_pools = {"train": ([], []), "val": ([], []), "test": ([], [])}

    for imgs, anns in (
        select(noi_images, noi_anns, noi_train_ids),
        select(detrac_images, detrac_anns, detrac_train_ids),
    ):
        add_to_pool(split_pools, "train", imgs, anns)
    for imgs, anns in (
        select(noi_images, noi_anns, noi_val_ids),
        select(detrac_images, detrac_anns, detrac_val_ids),
    ):
        add_to_pool(split_pools, "val", imgs, anns)
    for imgs, anns in (
        select(noi_images, noi_anns, noi_test_ids),
        select(detrac_images, detrac_anns, detrac_test_ids),
    ):
        add_to_pool(split_pools, "test", imgs, anns)

    extra_source_results = []
    for extra_path in args.extra:
        result, skip_counts = load_extra_source_split(extra_path)
        extra_source_results.append((extra_path, result, skip_counts))
        for split, (imgs, anns) in result.items():
            add_to_pool(split_pools, split, imgs, anns)

    categories = [{"id": v, "name": k} for k, v in TARGET_CATEGORIES.items()]

    for name, (imgs, anns) in split_pools.items():
        if not imgs:
            raise ValueError(f"{name} split has zero images after merging sources")

    def _format_counts(annotations):
        counts = Counter(ann["category_id"] for ann in annotations)
        return ", ".join(
            f"{cat_name}: {counts.get(cat_id, 0)}"
            for cat_name, cat_id in TARGET_CATEGORIES.items()
        )

    if args.dry_run:
        print("Dry run: would create the following splits:")
        for name, (imgs, anns) in split_pools.items():
            print(f"  {name}: {len(imgs)} images, {len(anns)} annotations")
            print(f"    {_format_counts(anns)}")
        for extra_path, _, skip_counts in extra_source_results:
            total_skipped = sum(skip_counts.values())
            parts = ", ".join(
                f"{key.replace('_', ' ')}: {count}"
                for key, count in skip_counts.items()
                if count
            )
            print(
                f"Extra {Path(extra_path).name}: skipped {total_skipped} annotations"
                + (f" ({parts})" if parts else "")
            )
        return

    output_dir = Path(args.output)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, (imgs, anns) in split_pools.items():
        imgs, anns = renumber(imgs, anns)
        json_path, num_images, num_annotations = build_merged_split_dataset(
            output_dir, name, imgs, anns, categories, use_symlink=args.symlink
        )
        val_images, val_annotations = validate_split(json_path)
        print(f"Wrote {name}: {num_images} images, {num_annotations} annotations")
        print(f"  {_format_counts(anns)}")
        print(
            f"  Validated {json_path.name}: {val_images} images, "
            f"{val_annotations} annotations"
        )

    for extra_path, _, skip_counts in extra_source_results:
        total_skipped = sum(skip_counts.values())
        parts = ", ".join(
            f"{key.replace('_', ' ')}: {count}"
            for key, count in skip_counts.items()
            if count
        )
        print(
            f"Extra {Path(extra_path).name}: skipped {total_skipped} annotations"
            + (f" ({parts})" if parts else "")
        )


if __name__ == "__main__":
    main()

