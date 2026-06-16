import json
from collections import Counter
from pathlib import Path

import pytest

from tools.prepare_qdataset_vehicles import (
    remap_categories,
    filter_dataset,
    dominant_class_split,
    load_and_transform,
    build_split_dataset,
)


NOI_CATEGORIES = [
    {"id": 0, "name": "car"},
    {"id": 1, "name": "car_ahead"},
    {"id": 2, "name": "bus"},
    {"id": 3, "name": "truck"},
    {"id": 4, "name": "pedestrian"},
]

NOI_ANNOTATIONS = [
    {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 10, 10]},
    {"id": 2, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]},
    {"id": 3, "image_id": 2, "category_id": 4, "bbox": [5, 5, 15, 15]},
]

NOI_IMAGES = [
    {"id": 1, "file_name": "a.jpg", "height": 100, "width": 100},
    {"id": 2, "file_name": "b.jpg", "height": 100, "width": 100},
]


def test_remap_categories_noi():
    mapping = {"car": "car", "car_ahead": "car", "bus": "bus", "truck": "truck"}
    source_id_to_name = {c["id"]: c["name"] for c in NOI_CATEGORIES}
    name_to_target = {"car": 0, "bus": 1, "truck": 2, "van": 3}
    remapped = remap_categories(NOI_ANNOTATIONS, source_id_to_name, mapping, name_to_target)
    assert len(remapped) == 2
    assert remapped[0]["category_id"] == 0
    assert remapped[1]["category_id"] == 0


def test_filter_dataset_drops_empty_images():
    mapping = {"car": "car", "car_ahead": "car", "bus": "bus", "truck": "truck"}
    source_id_to_name = {c["id"]: c["name"] for c in NOI_CATEGORIES}
    name_to_target = {"car": 0, "bus": 1, "truck": 2, "van": 3}
    remapped = remap_categories(NOI_ANNOTATIONS, source_id_to_name, mapping, name_to_target)
    images, annotations = filter_dataset(NOI_IMAGES, remapped)
    assert len(images) == 1
    assert images[0]["id"] == 1
    assert len(annotations) == 2


def test_dominant_class_split():
    images = [
        {"id": i}
        for i in range(1, 41)
    ]
    annotations = [
        {"image_id": img_id, "category_id": (img_id - 1) % 4}
        for img_id in range(1, 41)
    ]
    train, val, test = dominant_class_split(
        images, annotations, train_frac=0.7, val_frac=0.15, seed=42
    )
    assert set(train + val + test) == set(range(1, 41))
    # Stratified splits preserve class balance with integer rounding; allow
    # one-sample deviations from the nominal 28/6/6 split.
    assert len(train) in (27, 28, 29)
    assert len(val) in (5, 6, 7)
    assert len(test) in (5, 6, 7)
    assert len(train) + len(val) + len(test) == 40

    def class_counts(ids):
        labels = [(img_id - 1) % 4 for img_id in ids]
        counts = {c: labels.count(c) for c in range(4)}
        return counts

    global_counts = {c: 10 for c in range(4)}
    for split in (train, val, test):
        expected_total = len(split)
        counts = class_counts(split)
        assert sum(counts.values()) == expected_total
        # Stratification should preserve every class in each split.
        assert all(counts[c] >= 1 for c in range(4))
        # Proportions should be close to the global 25% per class.
        for c in range(4):
            assert abs(counts[c] / expected_total - global_counts[c] / 40) <= 0.15


def test_dominant_class_split_defaults():
    images = [{"id": i} for i in range(1, 11)]
    annotations = [
        {"image_id": i, "category_id": (i - 1) % 4} for i in range(1, 11)
    ]
    with pytest.warns(UserWarning, match="Falling back to non-stratified"):
        train, val, test = dominant_class_split(images, annotations)
    assert len(train) == 8
    assert len(val) == 1
    assert len(test) == 1
    assert set(train + val + test) == set(range(1, 11))


def test_dominant_class_split_unannotated_image():
    images = [{"id": i} for i in range(1, 5)]
    annotations = [{"image_id": i, "category_id": 0} for i in range(2, 5)]
    with pytest.raises(ValueError, match="Found images without annotations"):
        dominant_class_split(images, annotations, train_frac=0.5, val_frac=0.25, seed=42)


def test_dominant_class_split_multiple_annotations():
    images = [{"id": i} for i in range(1, 9)]
    annotations = [
        # Image 1 has mixed annotations; dominant class is 1 (two vs one).
        {"image_id": 1, "category_id": 0},
        {"image_id": 1, "category_id": 1},
        {"image_id": 1, "category_id": 1},
        {"image_id": 2, "category_id": 0},
        {"image_id": 3, "category_id": 0},
        {"image_id": 4, "category_id": 1},
        {"image_id": 5, "category_id": 1},
        {"image_id": 6, "category_id": 1},
        {"image_id": 7, "category_id": 1},
        {"image_id": 8, "category_id": 1},
    ]
    with pytest.warns(UserWarning, match="Falling back to non-stratified"):
        train, val, test = dominant_class_split(
            images, annotations, train_frac=0.625, val_frac=0.25, seed=42
        )
    assert len(train) + len(val) + len(test) == 8
    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0
    assert set(train + val + test) == set(range(1, 9))

    def dominant_label(img_id):
        img_anns = [a for a in annotations if a["image_id"] == img_id]
        counts = Counter(a["category_id"] for a in img_anns)
        return counts.most_common(1)[0][0]

    all_splits = {"train": train, "val": val, "test": test}
    observed = {
        name: [dominant_label(img_id) for img_id in ids]
        for name, ids in all_splits.items()
    }
    total_zeros = sum(labels.count(0) for labels in observed.values())
    total_ones = sum(labels.count(1) for labels in observed.values())
    assert total_zeros == 2
    assert total_ones == 6


def test_dominant_class_split_invalid_fractions():
    images = [{"id": 1}]
    annotations = []
    with pytest.raises(ValueError, match="train_frac and val_frac must be positive"):
        dominant_class_split(images, annotations, train_frac=0.0, val_frac=0.1)
    with pytest.raises(ValueError, match="train_frac and val_frac must be positive"):
        dominant_class_split(images, annotations, train_frac=0.8, val_frac=-0.1)
    with pytest.raises(ValueError, match="train_frac \\+ val_frac must be less than 1"):
        dominant_class_split(images, annotations, train_frac=0.8, val_frac=0.2)
    with pytest.raises(ValueError, match="train_frac \\+ val_frac must be less than 1"):
        dominant_class_split(images, annotations, train_frac=0.8, val_frac=0.3)


def test_load_and_transform(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "img1.jpg").write_text("fake")
    (source_dir / "img2.jpg").write_text("fake")

    coco = {
        "categories": [
            {"id": 0, "name": "car"},
            {"id": 1, "name": "bus"},
        ],
        "images": [
            {"id": 1, "file_name": "img1.jpg", "height": 10, "width": 10},
            {"id": 2, "file_name": "img2.jpg", "height": 10, "width": 10},
        ],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
            {"id": 11, "image_id": 2, "category_id": 99, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
        ],
    }
    json_path = tmp_path / "input.json"
    json_path.write_text(json.dumps(coco))

    mapping = {"car": "car", "bus": "bus"}
    images, annotations = load_and_transform(json_path, source_dir, mapping)
    assert len(images) == 1
    assert images[0]["file_name"] == "img1.jpg"
    assert len(annotations) == 1
    assert annotations[0]["category_id"] == 0


def test_build_split_dataset(tmp_path):
    categories = [{"id": 0, "name": "car"}]
    images = [{"id": 1, "file_name": "img1.jpg", "height": 10, "width": 10}]
    annotations = [{"id": 10, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0}]

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "img1.jpg").write_text("fake")

    output_dir = tmp_path / "out"
    build_split_dataset(output_dir, "train", images, annotations, categories, src_dir)

    assert (output_dir / "train" / "images" / "img1.jpg").exists()
    ann_path = output_dir / "train" / "instances_train.json"
    assert ann_path.exists()
    data = json.loads(ann_path.read_text())
    assert data["categories"] == categories
    assert len(data["images"]) == 1
    assert len(data["annotations"]) == 1

