import json
import pytest
import re
import sys
import warnings
from collections import Counter
from pathlib import Path
from tools.prepare_qdataset_vehicles import (
    add_to_pool,
    build_merged_split_dataset,
    dominant_class_split,
    EXTRA_SOURCE_CONFIGS,
    filter_dataset,
    load_and_transform,
    load_extra_source_split,
    load_source,
    main,
    remap_categories,
    renumber,
    validate_split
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


@pytest.fixture
def sample_coco_sources(tmp_path):
    """Create minimal NOI-like and DETRAC-like COCO datasets on disk."""
    noi_dir = tmp_path / "noi"
    noi_dir.mkdir()
    for i in (1, 2, 3):
        (noi_dir / f"noi{i}.jpg").write_text("a")
    noi_coco = {
        "categories": [
            {"id": 0, "name": "car"},
            {"id": 1, "name": "bus"},
        ],
        "images": [
            {"id": 1, "file_name": "noi/noi1.jpg", "height": 10, "width": 10},
            {"id": 2, "file_name": "noi/noi2.jpg", "height": 10, "width": 10},
            {"id": 3, "file_name": "noi/noi3.jpg", "height": 10, "width": 10},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 1, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
            {"id": 3, "image_id": 3, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
        ],
    }
    noi_json = tmp_path / "noi.json"
    noi_json.write_text(json.dumps(noi_coco))

    detrac_dir = tmp_path / "detrac"
    detrac_dir.mkdir()
    for i in (1, 2, 3):
        (detrac_dir / f"detrac{i}.jpg").write_text("b")
    detrac_coco = {
        "categories": [
            {"id": 0, "name": "car"},
            {"id": 1, "name": "van"},
        ],
        "images": [
            {"id": 1, "file_name": "detrac/detrac1.jpg", "height": 10, "width": 10},
            {"id": 2, "file_name": "detrac/detrac2.jpg", "height": 10, "width": 10},
            {"id": 3, "file_name": "detrac/detrac3.jpg", "height": 10, "width": 10},
        ],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
            {"id": 11, "image_id": 2, "category_id": 1, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
            {"id": 12, "image_id": 3, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
        ],
    }
    detrac_json = tmp_path / "detrac.json"
    detrac_json.write_text(json.dumps(detrac_coco))

    return noi_json, detrac_json


def test_remap_categories_noi():
    mapping = {"car": "car", "car_ahead": "car", "bus": "bus", "truck": "truck"}
    source_id_to_name = {c["id"]: c["name"] for c in NOI_CATEGORIES}
    name_to_target = {"car": 0, "bus": 1, "truck": 2, "van": 3}
    remapped, skip_counts = remap_categories(NOI_ANNOTATIONS, source_id_to_name, mapping, name_to_target)
    assert len(remapped) == 2
    assert remapped[0]["category_id"] == 0
    assert remapped[1]["category_id"] == 0
    assert skip_counts == {
        "unknown_source_category": 0,
        "unmapped_source_class": 1,
        "unknown_target_class": 0,
    }


def test_filter_dataset_drops_empty_images():
    mapping = {"car": "car", "car_ahead": "car", "bus": "bus", "truck": "truck"}
    source_id_to_name = {c["id"]: c["name"] for c in NOI_CATEGORIES}
    name_to_target = {"car": 0, "bus": 1, "truck": 2, "van": 3}
    remapped, skip_counts = remap_categories(NOI_ANNOTATIONS, source_id_to_name, mapping, name_to_target)
    images, annotations = filter_dataset(NOI_IMAGES, remapped)
    assert len(images) == 1
    assert images[0]["id"] == 1
    assert len(annotations) == 2
    assert skip_counts["unmapped_source_class"] == 1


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
    with pytest.raises(ValueError, match=r"train_frac \+ val_frac must be less than 1"):
        dominant_class_split(images, annotations, train_frac=0.8, val_frac=0.2)
    with pytest.raises(ValueError, match=r"train_frac \+ val_frac must be less than 1"):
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
    images, annotations, skip_counts = load_and_transform(json_path, source_dir, mapping)
    assert len(images) == 1
    assert Path(images[0]["file_name"]) == source_dir / "img1.jpg"
    assert Path(images[0]["file_name"]).is_absolute()
    assert len(annotations) == 1
    assert annotations[0]["category_id"] == 0
    assert skip_counts == {
        "unknown_source_category": 1,
        "unmapped_source_class": 0,
        "unknown_target_class": 0,
    }


def test_renumber():
    original_images = [
        {"id": 10, "file_name": "a.jpg"},
        {"id": 5, "file_name": "b.jpg"},
    ]
    original_annotations = [
        {"id": 100, "image_id": 10, "category_id": 0},
        {"id": 200, "image_id": 5, "category_id": 1},
        {"id": 300, "image_id": 10, "category_id": 0},
    ]
    images, annotations = renumber(original_images, original_annotations)
    assert [img["id"] for img in images] == [1, 2]
    assert images[0]["file_name"] == "a.jpg"
    assert [ann["id"] for ann in annotations] == [1, 2, 3]
    assert [ann["image_id"] for ann in annotations] == [1, 2, 1]
    assert [img["id"] for img in original_images] == [10, 5]
    assert [ann["id"] for ann in original_annotations] == [100, 200, 300]


def test_build_merged_split_dataset(tmp_path):
    categories = [{"id": 0, "name": "car"}]

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "img1.jpg").write_text("fake")

    images = [{"id": 1, "file_name": str(src_dir / "img1.jpg"), "height": 10, "width": 10}]
    annotations = [{"id": 10, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0}]

    output_dir = tmp_path / "out"
    json_path, num_images, num_annotations = build_merged_split_dataset(
        output_dir, "train", images, annotations, categories
    )

    assert (output_dir / "train" / "images" / "img1.jpg").exists()
    ann_path = output_dir / "annotations" / "instances_train.json"
    assert ann_path.exists()
    data = json.loads(ann_path.read_text())
    assert data["categories"] == categories
    assert len(data["images"]) == 1
    assert len(data["annotations"]) == 1
    assert num_images == 1
    assert num_annotations == 1


def test_build_merged_split_dataset_does_not_mutate_input(tmp_path):
    categories = [{"id": 0, "name": "car"}]

    src_dir = tmp_path / "src"
    (src_dir / "rel").mkdir(parents=True)
    (src_dir / "rel" / "img1.jpg").write_text("fake")

    images = [{"id": 1, "file_name": str(src_dir / "rel" / "img1.jpg"), "height": 10, "width": 10}]
    annotations = [{"id": 10, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0}]

    original_file_name = images[0]["file_name"]
    json_path, num_images, num_annotations = build_merged_split_dataset(
        tmp_path / "out", "train", images, annotations, categories
    )
    assert images[0]["file_name"] == original_file_name
    assert num_images == 1
    assert num_annotations == 1


def test_build_merged_split_dataset_missing_image_dropped(tmp_path):
    categories = [{"id": 0, "name": "car"}]

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "present.jpg").write_text("fake")

    images = [
        {"id": 1, "file_name": str(src_dir / "present.jpg"), "height": 10, "width": 10},
        {"id": 2, "file_name": str(src_dir / "missing.jpg"), "height": 10, "width": 10},
    ]
    annotations = [
        {"id": 10, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
        {"id": 11, "image_id": 2, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
    ]

    output_dir = tmp_path / "out"
    with pytest.warns(UserWarning, match="Missing image"):
        json_path, num_images, num_annotations = build_merged_split_dataset(
            output_dir, "train", images, annotations, categories
        )

    data = json.loads(json_path.read_text())
    assert len(data["images"]) == 1
    assert len(data["annotations"]) == 1
    assert num_images == 1
    assert num_annotations == 1
    assert data["images"][0]["file_name"] == "present.jpg"
    assert data["annotations"][0]["image_id"] == 1
    assert (output_dir / "train" / "images" / "present.jpg").exists()


def test_build_merged_split_dataset_symlink_fallback_on_error(tmp_path, monkeypatch):
    categories = [{"id": 0, "name": "car"}]

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "img1.jpg").write_text("fake")

    images = [{"id": 1, "file_name": str(src_dir / "img1.jpg"), "height": 10, "width": 10}]
    annotations = [{"id": 10, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0}]

    def _raising_symlink_to(self, target):
        raise OSError("simulated symlink failure")

    monkeypatch.setattr(Path, "symlink_to", _raising_symlink_to)

    output_dir = tmp_path / "out"
    with pytest.warns(UserWarning, match="symlink"):
        json_path, num_images, num_annotations = build_merged_split_dataset(
            output_dir, "train", images, annotations, categories, use_symlink=True
        )

    data = json.loads(json_path.read_text())
    assert len(data["images"]) == 1
    assert num_images == 1
    assert num_annotations == 1
    assert (output_dir / "train" / "images" / "img1.jpg").exists()


def test_build_merged_split_dataset_deduplicates_basenames(tmp_path):
    categories = [{"id": 0, "name": "car"}]

    src_dir = tmp_path / "src"
    (src_dir / "a").mkdir(parents=True)
    (src_dir / "b").mkdir(parents=True)
    (src_dir / "a" / "img1.jpg").write_text("fake1")
    (src_dir / "b" / "img1.jpg").write_text("fake2")

    images = [
        {"id": 1, "file_name": str(src_dir / "a" / "img1.jpg"), "height": 10, "width": 10},
        {"id": 2, "file_name": str(src_dir / "b" / "img1.jpg"), "height": 10, "width": 10},
    ]
    annotations = [
        {"id": 10, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
        {"id": 11, "image_id": 2, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
    ]

    output_dir = tmp_path / "out"
    json_path, num_images, num_annotations = build_merged_split_dataset(
        output_dir, "train", images, annotations, categories
    )

    data = json.loads(json_path.read_text())
    assert len(data["images"]) == 2
    assert num_images == 2
    assert num_annotations == 2
    file_names = {img["file_name"] for img in data["images"]}
    assert file_names == {"img1.jpg", "img1_1.jpg"}
    assert (output_dir / "train" / "images" / "img1.jpg").exists()
    assert (output_dir / "train" / "images" / "img1_1.jpg").exists()


def test_validate_split(tmp_path):
    categories = [
        {"id": 0, "name": "car"},
        {"id": 1, "name": "bus"},
        {"id": 2, "name": "truck"},
        {"id": 3, "name": "van"},
    ]

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "img1.jpg").write_text("fake")

    images = [
        {"id": 1, "file_name": str(src_dir / "img1.jpg"), "height": 10, "width": 10}
    ]
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0}
    ]

    output_dir = tmp_path / "out"
    json_path, _, _ = build_merged_split_dataset(
        output_dir, "train", images, annotations, categories
    )

    num_images, num_annotations = validate_split(json_path)
    assert num_images == 1
    assert num_annotations == 1


def test_build_merged_split_dataset_cleans_existing_image_dir(tmp_path):
    categories = [{"id": 0, "name": "car"}]

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "img1.jpg").write_text("fake")

    images = [{"id": 1, "file_name": str(src_dir / "img1.jpg"), "height": 10, "width": 10}]
    annotations = [{"id": 10, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0}]

    output_dir = tmp_path / "out"
    stale_image = output_dir / "train" / "images" / "stale.jpg"
    stale_image.parent.mkdir(parents=True)
    stale_image.write_text("stale")

    build_merged_split_dataset(output_dir, "train", images, annotations, categories)
    assert not stale_image.exists()
    assert (output_dir / "train" / "images" / "img1.jpg").exists()


def test_build_merged_split_dataset_copies_source_image(tmp_path):
    categories = [{"id": 0, "name": "car"}]
    images = [{"id": 1, "file_name": "img1.jpg", "height": 10, "width": 10}]
    annotations = [
        {"id": 10, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0}
    ]

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "img1.jpg").write_text("fake")

    images = [{"id": 1, "file_name": str(src_dir / "img1.jpg"), "height": 10, "width": 10}]

    output_dir = tmp_path / "out"
    build_merged_split_dataset(output_dir, "train", images, annotations, categories)

    assert (output_dir / "train" / "images" / "img1.jpg").exists()
    ann_path = output_dir / "annotations" / "instances_train.json"
    assert ann_path.exists()
    data = json.loads(ann_path.read_text())
    assert data["categories"] == categories
    assert len(data["images"]) == 1
    assert len(data["annotations"]) == 1
    assert data["images"][0]["file_name"] == "img1.jpg"


def test_main_integration(tmp_path, monkeypatch, sample_coco_sources):
    noi_json, detrac_json = sample_coco_sources

    output_dir = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_qdataset_vehicles",
            "--noi",
            str(noi_json),
            "--detrac",
            str(detrac_json),
            "--output",
            str(output_dir),
            "--seed",
            "42",
        ],
    )
    main()

    total_images = 0
    total_annotations = 0
    for split in ("train", "val", "test"):
        ann_path = output_dir / "annotations" / f"instances_{split}.json"
        assert ann_path.exists()
        data = json.loads(ann_path.read_text())
        total_images += len(data["images"])
        total_annotations += len(data["annotations"])
        for img in data["images"]:
            assert (output_dir / split / "images" / img["file_name"]).exists()
    assert total_images == 6
    assert total_annotations == 6


def test_main_integration_symlink(tmp_path, monkeypatch, sample_coco_sources):
    noi_json, detrac_json = sample_coco_sources

    output_dir = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_qdataset_vehicles",
            "--noi",
            str(noi_json),
            "--detrac",
            str(detrac_json),
            "--output",
            str(output_dir),
            "--seed",
            "42",
            "--symlink",
        ],
    )
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        main()

    total_images = 0
    for split in ("train", "val", "test"):
        ann_path = output_dir / "annotations" / f"instances_{split}.json"
        assert ann_path.exists()
        data = json.loads(ann_path.read_text())
        total_images += len(data["images"])
        for img in data["images"]:
            output_image = output_dir / split / "images" / img["file_name"]
            assert output_image.exists()
            if not output_image.is_symlink():
                assert any("symlink" in str(warning.message) for warning in recorded)
    assert total_images == 6


def test_main_integration_with_extra(tmp_path, monkeypatch, sample_coco_sources):
    noi_json, detrac_json = sample_coco_sources

    extra_dir = tmp_path / "vehicle.v1i.coco"
    for split in ["train", "valid", "test"]:
        img_dir = extra_dir / split
        img_dir.mkdir(parents=True)
        (img_dir / f"{split}_img.jpg").write_text("extra")
        coco = {
            "categories": [
                {"id": 0, "name": "car"},
                {"id": 1, "name": "Bus"},
                {"id": 2, "name": "truck"},
                {"id": 3, "name": "Motorcycle"},
            ],
            "images": [
                {"id": 1, "file_name": f"{split}_img.jpg", "height": 10, "width": 10},
            ],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
                {"id": 2, "image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
                {"id": 3, "image_id": 1, "category_id": 3, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
            ],
        }
        (img_dir / "_annotations.coco.json").write_text(json.dumps(coco))

    output_dir = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_qdataset_vehicles",
            "--noi",
            str(noi_json),
            "--detrac",
            str(detrac_json),
            "--extra",
            str(extra_dir),
            "--output",
            str(output_dir),
            "--seed",
            "42",
        ],
    )
    main()

    total_images = 0
    total_annotations = 0
    for split in ("train", "val", "test"):
        ann_path = output_dir / "annotations" / f"instances_{split}.json"
        assert ann_path.exists()
        data = json.loads(ann_path.read_text())
        total_images += len(data["images"])
        total_annotations += len(data["annotations"])
        for img in data["images"]:
            assert (output_dir / split / "images" / img["file_name"]).exists()
    assert total_images == 9
    assert total_annotations == 12


def test_load_source_merges_zero_based_jsons(tmp_path):
    """Roboflow COCO exports often start image IDs at 0; merging must not collide."""
    mapping = {"car": "car"}

    source_dir = tmp_path / "source"
    source_dir.mkdir()

    first_dir = source_dir / "first"
    first_dir.mkdir()
    (first_dir / "a.jpg").write_text("a")
    first_coco = {
        "categories": [{"id": 0, "name": "car"}],
        "images": [{"id": 0, "file_name": "a.jpg", "height": 10, "width": 10}],
        "annotations": [{"id": 0, "image_id": 0, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0}],
    }
    (first_dir / "_annotations.coco.json").write_text(json.dumps(first_coco))

    second_dir = source_dir / "second"
    second_dir.mkdir()
    (second_dir / "b.jpg").write_text("b")
    second_coco = {
        "categories": [{"id": 0, "name": "car"}],
        "images": [{"id": 0, "file_name": "b.jpg", "height": 10, "width": 10}],
        "annotations": [{"id": 0, "image_id": 0, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0}],
    }
    (second_dir / "_annotations.coco.json").write_text(json.dumps(second_coco))

    images, annotations = load_source(source_dir, mapping)
    assert len(images) == 2
    assert len({img["id"] for img in images}) == 2
    assert {img["id"] for img in images} == {0, 1}
    assert len(annotations) == 2
    assert len({ann["id"] for ann in annotations}) == 2
    assert {ann["image_id"] for ann in annotations} == {0, 1}


def test_main_zero_based_source_ids_no_duplicates(tmp_path, monkeypatch):
    """Cross-source offset must handle zero-based IDs without collisions."""
    noi_dir = tmp_path / "noi"
    noi_dir.mkdir()
    noi_images = []
    noi_anns = []
    for i in range(5):
        (noi_dir / f"noi{i}.jpg").write_text("a")
        noi_images.append({"id": i, "file_name": f"noi{i}.jpg", "height": 10, "width": 10})
        noi_anns.append({"id": i, "image_id": i, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0})
    noi_coco = {"categories": [{"id": 0, "name": "car"}], "images": noi_images, "annotations": noi_anns}
    (noi_dir / "_annotations.coco.json").write_text(json.dumps(noi_coco))

    detrac_dir = tmp_path / "detrac"
    detrac_dir.mkdir()
    detrac_images = []
    detrac_anns = []
    for i in range(5):
        (detrac_dir / f"detrac{i}.jpg").write_text("b")
        detrac_images.append({"id": i, "file_name": f"detrac{i}.jpg", "height": 10, "width": 10})
        detrac_anns.append({"id": i, "image_id": i, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0})
    detrac_coco = {"categories": [{"id": 0, "name": "car"}], "images": detrac_images, "annotations": detrac_anns}
    (detrac_dir / "_annotations.coco.json").write_text(json.dumps(detrac_coco))

    output_dir = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_qdataset_vehicles",
            "--noi",
            str(noi_dir),
            "--detrac",
            str(detrac_dir),
            "--output",
            str(output_dir),
            "--seed",
            "42",
        ],
    )
    main()

    total_images = 0
    for split in ("train", "val", "test"):
        ann_path = output_dir / "annotations" / f"instances_{split}.json"
        data = json.loads(ann_path.read_text())
        ids = [img["id"] for img in data["images"]]
        assert len(ids) == len(set(ids)), f"duplicate image IDs in {split}"
        ann_ids = [ann["id"] for ann in data["annotations"]]
        assert len(ann_ids) == len(set(ann_ids)), f"duplicate annotation IDs in {split}"
        total_images += len(ids)
    assert total_images == 10


def test_load_source_single_json_file(tmp_path):
    """load_source must accept a single COCO JSON file path."""
    mapping = {"car": "car"}

    (tmp_path / "a.jpg").write_text("a")
    coco = {
        "categories": [{"id": 0, "name": "car"}],
        "images": [{"id": 1, "file_name": "a.jpg", "height": 10, "width": 10}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0}],
    }
    json_path = tmp_path / "input.json"
    json_path.write_text(json.dumps(coco))

    images, annotations = load_source(json_path, mapping)
    assert len(images) == 1
    assert images[0]["id"] == 1
    assert Path(images[0]["file_name"]) == tmp_path / "a.jpg"
    assert Path(images[0]["file_name"]).is_absolute()
    assert len(annotations) == 1
    assert annotations[0]["id"] == 1
    assert annotations[0]["image_id"] == 1


def test_main_dry_run_does_not_create_files(tmp_path, monkeypatch):
    noi_dir = tmp_path / "noi"
    noi_dir.mkdir()
    for i in (1, 2, 3):
        (noi_dir / f"noi{i}.jpg").write_text("a")
    noi_coco = {
        "categories": [
            {"id": 0, "name": "car"},
            {"id": 1, "name": "bus"},
        ],
        "images": [
            {"id": 1, "file_name": "noi/noi1.jpg", "height": 10, "width": 10},
            {"id": 2, "file_name": "noi/noi2.jpg", "height": 10, "width": 10},
            {"id": 3, "file_name": "noi/noi3.jpg", "height": 10, "width": 10},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 1, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
            {"id": 3, "image_id": 3, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
        ],
    }
    noi_json = tmp_path / "noi.json"
    noi_json.write_text(json.dumps(noi_coco))

    detrac_dir = tmp_path / "detrac"
    detrac_dir.mkdir()
    for i in (1, 2, 3):
        (detrac_dir / f"detrac{i}.jpg").write_text("b")
    detrac_coco = {
        "categories": [
            {"id": 0, "name": "car"},
            {"id": 1, "name": "van"},
        ],
        "images": [
            {"id": 1, "file_name": "detrac/detrac1.jpg", "height": 10, "width": 10},
            {"id": 2, "file_name": "detrac/detrac2.jpg", "height": 10, "width": 10},
            {"id": 3, "file_name": "detrac/detrac3.jpg", "height": 10, "width": 10},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 1, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
            {"id": 3, "image_id": 3, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
        ],
    }
    detrac_json = tmp_path / "detrac.json"
    detrac_json.write_text(json.dumps(detrac_coco))

    output_dir = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_qdataset_vehicles",
            "--noi",
            str(noi_json),
            "--detrac",
            str(detrac_json),
            "--output",
            str(output_dir),
            "--dry-run",
        ],
    )
    main()
    assert not output_dir.exists()


def test_main_help(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_qdataset_vehicles",
            "--help",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "--noi" in captured.out
    assert "--detrac" in captured.out
    assert "--extra" in captured.out
    assert "--output" in captured.out
    assert "--seed" in captured.out
    assert "--dry-run" in captured.out
    assert "--symlink" in captured.out


@pytest.mark.slow
def test_main_dry_run_real_sources(tmp_path, monkeypatch, capsys):
    repo_root = Path(__file__).resolve().parents[1]
    noi_path = repo_root / ".." / "Q-ANPR" / "datasets" / "YOLO26" / "Vehicles" / "N_O_1.v36i.coco"
    detrac_path = repo_root / ".." / "Q-ANPR" / "datasets" / "YOLO26" / "Vehicles" / "UA-DETRAC-DATASET-10K.v2-2024-11-14-3-48pm.coco"

    if not noi_path.exists() or not detrac_path.exists():
        pytest.skip("Real NOI/DETRAC sources not available")

    output_dir = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_qdataset_vehicles",
            "--noi",
            str(noi_path),
            "--detrac",
            str(detrac_path),
            "--output",
            str(output_dir),
            "--dry-run",
        ],
    )
    main()

    captured = capsys.readouterr()
    assert "Dry run: would create the following splits:" in captured.out

    split_pattern = re.compile(
        r"^\s+(train|val|test):\s+(\d+)\s+images,\s+(\d+)\s+annotations",
        re.MULTILINE,
    )
    class_pattern = re.compile(r"\b(car|bus|truck|van):\s+(\d+)")

    split_matches = split_pattern.findall(captured.out)
    assert len(split_matches) == 3, f"Expected 3 split lines, got: {split_matches}"

    total_images = 0
    total_annotations = 0
    for name, img_count_str, ann_count_str in split_matches:
        img_count = int(img_count_str)
        ann_count = int(ann_count_str)
        assert img_count > 0, f"{name} has zero images"
        assert ann_count > 0, f"{name} has zero annotations"
        total_images += img_count
        total_annotations += ann_count

    assert total_images > 0
    assert total_annotations > 0

    class_counts = {name: 0 for name in ("car", "bus", "truck", "van")}
    for class_name, count_str in class_pattern.findall(captured.out):
        class_counts[class_name] += int(count_str)
    for class_name, total in class_counts.items():
        assert total > 0, f"No annotations found for class {class_name}"

    assert not output_dir.exists()


def test_extra_source_mapping_keys():
    names = [
        "augmented-truck.v1i.coco",
        "vehicle.v1i.coco",
        "vehicle.v1i.coco(1)",
        "Traffic_Classification_2023.v3i.coco",
        "Vehicle type.v4i.coco",
        "Vehicles.v2i.coco",
    ]
    for name in names:
        assert name in EXTRA_SOURCE_CONFIGS, f"missing config for {name}"
        cfg = EXTRA_SOURCE_CONFIGS[name]
        assert "mapping" in cfg
        assert "splits" in cfg


def test_load_extra_source_split(tmp_path):
    source_dir = tmp_path / "vehicle.v1i.coco"
    (source_dir / "train").mkdir(parents=True)
    (source_dir / "valid").mkdir(parents=True)
    (source_dir / "test").mkdir(parents=True)

    for split in ["train", "valid", "test"]:
        img_dir = source_dir / split
        (img_dir / f"{split}_img.jpg").write_text("fake")
        coco = {
            "categories": [
                {"id": 0, "name": "car"},
                {"id": 1, "name": "Bus"},
                {"id": 2, "name": "truck"},
                {"id": 3, "name": "Motorcycle"},
            ],
            "images": [
                {"id": 1, "file_name": f"{split}_img.jpg", "height": 10, "width": 10},
            ],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
                {"id": 2, "image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
                {"id": 3, "image_id": 1, "category_id": 3, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
            ],
        }
        with open(img_dir / "_annotations.coco.json", "w", encoding="utf-8") as f:
            json.dump(coco, f)

    result, skip_counts = load_extra_source_split(source_dir)
    assert set(result.keys()) == {"train", "val", "test"}
    for split in ["train", "val", "test"]:
        assert isinstance(result[split], tuple)
        imgs, anns = result[split]
        assert len(imgs) == 1
        assert len(anns) == 2
        assert all(a["category_id"] in {0, 1} for a in anns)

    assert skip_counts == {
        "unknown_source_category": 0,
        "unmapped_source_class": 3,
        "unknown_target_class": 0,
    }


def test_add_to_pool_offsets_annotation_ids():
    """Regression test: separate image/annotation offsets prevent ID collisions."""
    pool_images = [
        {"id": 1, "file_name": "a.jpg", "height": 10, "width": 10},
        {"id": 2, "file_name": "b.jpg", "height": 10, "width": 10},
    ]
    pool_annotations = [
        {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
        {"id": 2, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
        {"id": 3, "image_id": 2, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
        {"id": 4, "image_id": 2, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0},
    ]
    split_pools = {
        "train": (list(pool_images), list(pool_annotations)),
        "val": ([], []),
        "test": ([], []),
    }

    extra_images = [
        {"id": 1, "file_name": "c.jpg", "height": 10, "width": 10}
    ]
    extra_annotations = [
        {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0}
    ]
    add_to_pool(split_pools, "train", extra_images, extra_annotations)

    pool_imgs, pool_anns = split_pools["train"]
    assert len(pool_imgs) == 3
    assert len(pool_anns) == 5

    ann_ids = [ann["id"] for ann in pool_anns]
    assert len(ann_ids) == len(set(ann_ids)), f"duplicate annotation IDs: {ann_ids}"

    image_ids = [img["id"] for img in pool_imgs]
    assert len(image_ids) == len(set(image_ids)), f"duplicate image IDs: {image_ids}"

    # Existing IDs are preserved; new IDs are offset by separate maxima.
    assert set(image_ids) == {1, 2, 4}
    assert set(ann_ids) == {1, 2, 3, 4, 6}


def test_add_to_pool_offsets_zero_based_ids():
    """Regression test: zero-based extra source IDs must not collide with the pool."""
    split_pools = {"train": ([], []), "val": ([], []), "test": ([], [])}

    existing_images = [
        {"id": 1, "file_name": "a.jpg", "height": 10, "width": 10}
    ]
    existing_annotations = [
        {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0}
    ]
    add_to_pool(split_pools, "train", existing_images, existing_annotations)

    extra_images = [
        {"id": 0, "file_name": "b.jpg", "height": 10, "width": 10}
    ]
    extra_annotations = [
        {"id": 0, "image_id": 0, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0}
    ]
    add_to_pool(split_pools, "train", extra_images, extra_annotations)

    pool_imgs, pool_anns = split_pools["train"]
    assert len(pool_imgs) == 2
    assert len(pool_anns) == 2

    image_ids = [img["id"] for img in pool_imgs]
    ann_ids = [ann["id"] for ann in pool_anns]
    assert len(image_ids) == len(set(image_ids)), f"duplicate image IDs: {image_ids}"
    assert len(ann_ids) == len(set(ann_ids)), f"duplicate annotation IDs: {ann_ids}"
    assert set(image_ids) == {2, 3}
    assert set(ann_ids) == {2, 3}

