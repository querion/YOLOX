import json
from pathlib import Path

from tools.prepare_qdataset_vehicles import remap_categories, filter_dataset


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
