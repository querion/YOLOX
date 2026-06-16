import json
from pathlib import Path

from tools.prepare_qdataset_vehicles import remap_categories, filter_dataset, dominant_class_split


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
        {"id": 1},
        {"id": 2},
        {"id": 3},
        {"id": 4},
        {"id": 5},
        {"id": 6},
        {"id": 7},
        {"id": 8},
        {"id": 9},
        {"id": 10},
    ]
    annotations = []
    for img_id in range(1, 11):
        annotations.append({"image_id": img_id, "category_id": img_id % 4})
    train, val, test = dominant_class_split(images, annotations, seed=42)
    assert len(train) == 8
    assert len(val) == 1
    assert len(test) == 1
    assert set(train + val + test) == set(range(1, 11))
