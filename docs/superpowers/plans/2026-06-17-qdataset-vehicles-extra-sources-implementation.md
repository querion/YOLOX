# YOLOX-Nano Vehicle Dataset — Extra Sources Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend `tools/prepare_qdataset_vehicles.py` to merge three additional COCO vehicle sources, later expanded to six, with source-specific class mapping and split preservation.

**Architecture:** Update the existing monolithic script to accept repeatable `--extra` source paths, resolve each source by directory name to a built-in mapping/split rule, and merge each source’s train/valid/test into the matching output split after preparing NOI and DETRAC.

**Tech Stack:** Python 3.10, `pycocotools`, `pathlib`, `argparse`, `shutil`, `sklearn.model_selection.StratifiedShuffleSplit` / `ShuffleSplit`.

---

## File Structure

- **Modify:** `tools/prepare_qdataset_vehicles.py` — add extra-source loading, split-preservation, and mappings.
- **Modify:** `AGENTS.md` — document the new CLI with `--extra` flags.
- **Modify:** `tests/test_prepare_qdataset_vehicles.py` — add tests for extra source mapping and split preservation.

---

### Task 1: Add extra source mappings and split loader

**Files:**
- Modify: `tools/prepare_qdataset_vehicles.py`
- Modify: `tests/test_prepare_qdataset_vehicles.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_prepare_qdataset_vehicles.py`:

```python
from tools.prepare_qdataset_vehicles import EXTRA_SOURCE_CONFIGS, load_extra_source_split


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
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python -m pytest tests/test_prepare_qdataset_vehicles.py::test_extra_source_mapping_keys -v
```

Expected: `ImportError` for `EXTRA_SOURCE_CONFIGS`.

- [ ] **Step 3: Write minimal implementation**

Add to `tools/prepare_qdataset_vehicles.py` after existing mappings:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python -m pytest tests/test_prepare_qdataset_vehicles.py::test_extra_source_mapping_keys -v
```

Expected: passing test.

- [ ] **Step 5: Commit**

```bash
git add tools/prepare_qdataset_vehicles.py tests/test_prepare_qdataset_vehicles.py
git commit -m "feat: add extra vehicle source mappings"
```

---

### Task 2: Implement per-split extra source loader

**Files:**
- Modify: `tools/prepare_qdataset_vehicles.py`
- Modify: `tests/test_prepare_qdataset_vehicles.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_prepare_qdataset_vehicles.py`:

```python
import json
import tempfile
from pathlib import Path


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

    result = load_extra_source_split(source_dir)
    assert set(result.keys()) == {"train", "val", "test"}
    for split in ["train", "val", "test"]:
        imgs, anns = result[split]
        assert len(imgs) == 1
        assert len(anns) == 2
        assert all(a["category_id"] in {0, 1} for a in anns)
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python -m pytest tests/test_prepare_qdataset_vehicles.py::test_load_extra_source_split -v
```

Expected: `ImportError` for `load_extra_source_split`.

- [ ] **Step 3: Write minimal implementation**

Add to `tools/prepare_qdataset_vehicles.py`:

```python
EXTRA_SPLIT_NAME_MAP = {
    "train": "train",
    "valid": "val",
    "test": "test",
}


def load_extra_source_split(source_dir):
    """Load an extra COCO source preserving its train/valid/test splits.

    Returns a dict mapping output split names ('train', 'val', 'test') to
    (images, annotations) tuples. The source directory name is used to look
    up the mapping configuration in EXTRA_SOURCE_CONFIGS.
    """
    source_dir = Path(source_dir)
    config = EXTRA_SOURCE_CONFIGS.get(source_dir.name)
    if config is None:
        known = ", ".join(sorted(EXTRA_SOURCE_CONFIGS.keys()))
        raise ValueError(
            f"Unknown extra source '{source_dir.name}'. "
            f"Known sources: {known}"
        )

    mapping = config["mapping"]
    result = {"train": ([], []), "val": ([], []), "test": ([], [])}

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
        images, annotations = load_and_transform(json_path, split_dir, mapping)
        output_split = EXTRA_SPLIT_NAME_MAP[split]
        result_imgs, result_anns = result[output_split]
        result_imgs.extend(images)
        result_anns.extend(annotations)

    return result
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python -m pytest tests/test_prepare_qdataset_vehicles.py::test_load_extra_source_split -v
```

Expected: passing test.

- [ ] **Step 5: Commit**

```bash
git add tools/prepare_qdataset_vehicles.py tests/test_prepare_qdataset_vehicles.py
git commit -m "feat: add per-split extra source loader"
```

---

### Task 3: Refactor main CLI to merge extras into output splits

**Files:**
- Modify: `tools/prepare_qdataset_vehicles.py`
- Modify: `tests/test_prepare_qdataset_vehicles.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_prepare_qdataset_vehicles.py`:

```python
from tools.prepare_qdataset_vehicles import build_merged_split_dataset


def test_build_merged_split_dataset(tmp_path):
    categories = [{"id": 0, "name": "car"}]
    images = [{"id": 1, "file_name": "img1.jpg", "height": 10, "width": 10}]
    annotations = [{"id": 10, "image_id": 1, "category_id": 0, "bbox": [0, 0, 1, 1], "area": 1, "iscrowd": 0}]

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "img1.jpg").write_text("fake")

    output_dir = tmp_path / "out"
    build_merged_split_dataset(output_dir, "train", images, annotations, categories)

    assert (output_dir / "train" / "images" / "img1.jpg").exists()
    ann_path = output_dir / "train" / "instances_train.json"
    assert ann_path.exists()
    data = json.loads(ann_path.read_text())
    assert data["categories"] == categories
    assert len(data["images"]) == 1
    assert len(data["annotations"]) == 1
    assert data["images"][0]["file_name"] == "img1.jpg"
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python -m pytest tests/test_prepare_qdataset_vehicles.py::test_build_merged_split_dataset -v
```

Expected: `ImportError` for `build_merged_split_dataset`.

- [ ] **Step 3: Write minimal implementation**

1. Rename `build_split_dataset` to `build_merged_split_dataset` and update it to handle already-absolute image paths and basename deduplication. Keep output `file_name` as bare basename (matching COCODataset expectation).

2. Add `--extra` argument to `argparse`:

```python
parser.add_argument(
    "--extra",
    action="append",
    default=[],
    help="Path to an extra COCO source directory (repeatable)",
)
```

3. Update `main()` to:
   - Load NOI and DETRAC as before.
   - Merge DETRAC train+valid, then split 80/10/10.
   - For each `--extra`, call `load_extra_source_split` and merge images/annotations into the matching split.
   - Renumber each split independently.
   - Call `build_merged_split_dataset` for each split.
   - Add per-source and per-split statistics printing.
   - Ensure `--dry-run` still prints counts without writing files.

Implementation sketch for `main()`:

```python
def main():
    parser = argparse.ArgumentParser(description="Prepare Qdataset_vehicles")
    parser.add_argument("--noi", required=True, help="Path to NOI COCO JSON or directory")
    parser.add_argument("--detrac", required=True, help="Path to DETRAC COCO JSON or directory")
    parser.add_argument("--extra", action="append", default=[], help="Extra COCO source directory")
    parser.add_argument("--output", required=True, help="Output dataset root")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split")
    parser.add_argument("--dry-run", action="store_true", help="Validate without writing")
    parser.add_argument("--symlink", action="store_true", help="Symlink images instead of copy")
    args = parser.parse_args()

    noi_images, noi_anns = load_source(args.noi, NOI_MAPPING, source_name="NOI")
    detrac_images, detrac_anns = load_source(args.detrac, DETRAC_MAPPING, source_name="DETRAC")

    # NOI 80/10/10
    noi_images, noi_anns = renumber(noi_images, noi_anns)
    noi_train_ids, noi_val_ids, noi_test_ids = dominant_class_split(
        noi_images, noi_anns, seed=args.seed
    )

    # DETRAC: merge train+valid then 80/10/10
    detrac_images, detrac_anns = renumber(detrac_images, detrac_anns)
    detrac_train_ids, detrac_val_ids, detrac_test_ids = dominant_class_split(
        detrac_images, detrac_anns, seed=args.seed
    )

    def select(images, annotations, ids):
        id_set = set(ids)
        imgs = [img for img in images if img["id"] in id_set]
        anns = [ann for ann in annotations if ann["image_id"] in id_set]
        return imgs, anns

    split_pools = {
        "train": list(select(noi_images, noi_anns, noi_train_ids)) + list(select(detrac_images, detrac_anns, detrac_train_ids)),
        "val": list(select(noi_images, noi_anns, noi_val_ids)) + list(select(detrac_images, detrac_anns, detrac_val_ids)),
        "test": list(select(noi_images, noi_anns, noi_test_ids)) + list(select(detrac_images, detrac_anns, detrac_test_ids)),
    }

    extra_source_results = []
    for extra_path in args.extra:
        result = load_extra_source_split(extra_path)
        extra_source_results.append((extra_path, result))
        for split, (imgs, anns) in result.items():
            split_pools[split][0].extend(imgs)
            split_pools[split][1].extend(anns)

    categories = [{"id": v, "name": k} for k, v in TARGET_CATEGORIES.items()]

    if args.dry_run:
        print("Dry run: would create the following splits:")
        for name, (imgs, anns) in split_pools.items():
            counts = Counter(ann["category_id"] for ann in anns)
            count_str = ", ".join(
                f"{cat_name}: {counts.get(cat_id, 0)}"
                for cat_name, cat_id in TARGET_CATEGORIES.items()
            )
            print(f"  {name}: {len(imgs)} images, {len(anns)} annotations")
            print(f"    {count_str}")
        return

    for name, (imgs, anns) in split_pools.items():
        imgs, anns = renumber(imgs, anns)
        json_path, num_images, num_annotations = build_merged_split_dataset(
            args.output, name, imgs, anns, categories, use_symlink=args.symlink
        )
        val_images, val_annotations = validate_split(json_path)
        counts = Counter(ann["category_id"] for ann in anns)
        count_str = ", ".join(
            f"{cat_name}: {counts.get(cat_id, 0)}"
            for cat_name, cat_id in TARGET_CATEGORIES.items()
        )
        print(f"Wrote {name}: {num_images} images, {num_annotations} annotations")
        print(f"  {count_str}")
        print(f"  Validated {json_path.name}: {val_images} images, {val_annotations} annotations")
```

- [ ] **Step 4: Run test to verify it passes**

Run:
```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python -m pytest tests/test_prepare_qdataset_vehicles.py -v
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add tools/prepare_qdataset_vehicles.py tests/test_prepare_qdataset_vehicles.py
git commit -m "feat: integrate extra sources into output splits"
```

---

### Task 4: Run dry-run on real data and validate counts

**Files:**
- Modify: `tools/prepare_qdataset_vehicles.py` if issues found

- [ ] **Step 1: Run dry-run**

```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python tools/prepare_qdataset_vehicles.py `
  --noi "Q-ANPR/datasets/YOLO26/Vehicles/N_O_1.v36i.coco" `
  --detrac "Q-ANPR/datasets/YOLO26/Vehicles/UA-DETRAC-DATASET-10K.v2-2024-11-14-3-48pm.coco" `
  --extra "Q-ANPR/datasets/YOLO26/Vehicles/augmented-truck.v1i.coco" `
  --extra "Q-ANPR/datasets/YOLO26/Vehicles/vehicle.v1i.coco" `
  --extra "Q-ANPR/datasets/YOLO26/Vehicles/vehicle.v1i.coco(1)" `
  --extra "Q-ANPR/datasets/YOLO26/Vehicles/Traffic_Classification_2023.v3i.coco" `
  --extra "Q-ANPR/datasets/YOLO26/Vehicles/Vehicle type.v4i.coco" `
  --extra "Q-ANPR/datasets/YOLO26/Vehicles/Vehicles.v2i.coco" `
  --output "Q-ANPR/datasets/Qdataset_vehicles" `
  --dry-run
```

Expected: prints per-split counts without errors.

- [ ] **Step 2: Commit any fixes**

```bash
git add tools/prepare_qdataset_vehicles.py
git commit -m "fix: handle real extra source dry-run edge cases"
```

---

### Task 5: Run full preparation and validate outputs

**Files:**
- Modify: `tools/prepare_qdataset_vehicles.py` if issues found

- [ ] **Step 1: Run full preparation**

```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python tools/prepare_qdataset_vehicles.py `
  --noi "Q-ANPR/datasets/YOLO26/Vehicles/N_O_1.v36i.coco" `
  --detrac "Q-ANPR/datasets/YOLO26/Vehicles/UA-DETRAC-DATASET-10K.v2-2024-11-14-3-48pm.coco" `
  --extra "Q-ANPR/datasets/YOLO26/Vehicles/augmented-truck.v1i.coco" `
  --extra "Q-ANPR/datasets/YOLO26/Vehicles/vehicle.v1i.coco" `
  --extra "Q-ANPR/datasets/YOLO26/Vehicles/vehicle.v1i.coco(1)" `
  --extra "Q-ANPR/datasets/YOLO26/Vehicles/Traffic_Classification_2023.v3i.coco" `
  --extra "Q-ANPR/datasets/YOLO26/Vehicles/Vehicle type.v4i.coco" `
  --extra "Q-ANPR/datasets/YOLO26/Vehicles/Vehicles.v2i.coco" `
  --output "Q-ANPR/datasets/Qdataset_vehicles"
```

Expected: dataset overwritten; images copied; JSONs written.

- [ ] **Step 2: Validate with pycocotools**

```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python - <<'PY'
from pycocotools.coco import COCO
import os
base = "Q-ANPR/datasets/Qdataset_vehicles"
for split in ["train", "val", "test"]:
    path = os.path.join(base, split, f"instances_{split}.json")
    coco = COCO(path)
    print(split, len(coco.imgs), len(coco.anns), {k: v["name"] for k, v in coco.cats.items()})
PY
```

Expected: each split loads; categories are {0: 'car', 1: 'bus', 2: 'truck', 3: 'van'}; counts match script output.

- [ ] **Step 3: Commit any fixes**

```bash
git add tools/prepare_qdataset_vehicles.py
git commit -m "fix: handle real extra source full-run edge cases"
```

---

### Task 6: Update AGENTS.md documentation

**Files:**
- Modify: `AGENTS.md`

- [ ] **Step 1: Update vehicle dataset preparation section**

Replace the existing vehicle dataset preparation block in `AGENTS.md` with:

```markdown
### Vehicle detector training dataset

Build `Q-ANPR/datasets/Qdataset_vehicles` from NOI, DETRAC, and additional vehicle sources. Run the command from inside `YOLOX/`:

```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python tools/prepare_qdataset_vehicles.py `
  --noi "..\Q-ANPR\datasets\YOLO26\Vehicles\N_O_1.v36i.coco" `
  --detrac "..\Q-ANPR\datasets\YOLO26\Vehicles\UA-DETRAC-DATASET-10K.v2-2024-11-14-3-48pm.coco" `
  --extra "..\Q-ANPR\datasets\YOLO26\Vehicles\augmented-truck.v1i.coco" `
  --extra "..\Q-ANPR\datasets\YOLO26\Vehicles\vehicle.v1i.coco" `
  --extra "..\Q-ANPR\datasets\YOLO26\Vehicles\vehicle.v1i.coco(1)" `
  --extra "..\Q-ANPR\datasets\YOLO26\Vehicles\Traffic_Classification_2023.v3i.coco" `
  --extra "..\Q-ANPR\datasets\YOLO26\Vehicles\Vehicle type.v4i.coco" `
  --extra "..\Q-ANPR\datasets\YOLO26\Vehicles\Vehicles.v2i.coco" `
  --output "..\Q-ANPR\datasets\Qdataset_vehicles"
```

Use `--dry-run` to preview splits without copying images.
```

- [ ] **Step 2: Commit**

```bash
git add AGENTS.md
git commit -m "docs: document extra vehicle sources in AGENTS.md"
```

---

### Task 7: Final verification

- [ ] **Step 1: Run full test suite for new module**

```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python -m pytest tests/test_prepare_qdataset_vehicles.py -v
```

Expected: all tests pass.

- [ ] **Step 2: Confirm experiment still loads**

```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python -c "from exps.example.q_anpr.yolox_nano_vehicle import Exp; print(Exp().data_dir)"
```

Expected: prints the resolved dataset path.

- [ ] **Step 3: Optional visual spot-check**

Run a small script to draw bounding boxes on 5 random images from each split and review them.

---

## Self-Review

### Spec coverage
- Extra source mappings → Task 1.
- Per-split extra source loading → Task 2.
- Merged output with NOI/DETRAC split rules → Task 3.
- Dry-run and full validation → Tasks 4, 5, 7.
- Documentation update → Task 6.

### Placeholder scan
- No TBD/TODO items.
- All code blocks contain concrete implementation.
- All commands include expected output.

### Type consistency
- `EXTRA_SOURCE_CONFIGS` keyed by directory name.
- `load_extra_source_split` returns consistent `{split: (images, annotations)}` shape.
- `build_merged_split_dataset` signature aligned with `build_split_dataset`.
