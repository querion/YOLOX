# YOLOX-Nano Vehicle Dataset Preparation Design

**Date:** 2026-06-16
**Topic:** yolox-nano-vehicle-dataset
**Status:** Draft (pending implementation plan)

## 1. Scope

Create a reproducible dataset-preparation pipeline that produces `Q-ANPR/datasets/Qdataset_vehicles` in COCO format, ready for training `exps/example/q_anpr/yolox_nano_vehicle.py`.

The pipeline merges two existing COCO-format vehicle sources:

- `Q-ANPR/datasets/YOLO26/Vehicles/N_O_1.v36i.coco` (NOI)
- `Q-ANPR/datasets/YOLO26/Vehicles/UA-DETRAC-DATASET-10K.v2-2024-11-14-3-48pm.coco` (DETRAC)

It applies source-specific class remapping and filtering, merges the results, renumbers IDs, splits the merged pool into train/val/test 80/10/10, copies images into split folders, and writes standard COCO annotation files.

## 2. Requirements

### Functional
- Read both source COCO datasets from their existing locations.
- Apply the class mappings defined in Section 3.
- Drop annotations and images that do not belong to the final four-class vocabulary.
- Renumber image and annotation IDs globally to avoid collisions between sources.
- Rewrite `file_name` entries to `images/<basename>` relative to each split folder.
- Copy images into `Q-ANPR/datasets/Qdataset_vehicles/{train,val,test}/images/`.
- Write `instances_train.json`, `instances_val.json`, `instances_test.json` under the corresponding split folders.
- Support a fixed random seed for reproducible splits.
- Print per-split class distributions and any warnings (missing files, dropped annotations, unknown categories).

### Non-functional
- The script must be runnable from the `YOLOX/` directory with the existing `venv_yolox` environment.
- Follow existing repo conventions: CLI with `--help`, `pathlib.Path` for paths, `print()`/`logging` progress output.
- Do not commit large model weights or datasets to git.
- Keep paths configurable via CLI arguments.

## 3. Class Mapping

Final vocabulary (compact IDs):

| Class | ID |
|---|---|
| car | 0 |
| bus | 1 |
| truck | 2 |
| van | 3 |

### NOI mapping

| Source class | Target class | Target ID |
|---|---|---|
| `car` | car | 0 |
| `car_ahead` | car | 0 |
| `bus` | bus | 1 |
| `truck` | truck | 2 |
| all other NOI classes | drop | — |

### DETRAC mapping

DETRAC labels are semantically swapped. Resolve them as follows:

| Source label | Resolved meaning | Target class | Target ID |
|---|---|---|---|
| `car` | car | car | 0 |
| `bus` | actually truck | truck | 2 |
| `van` | actually bus | bus | 1 |
| `truck` | actually van | van | 3 |
| all other DETRAC classes | drop | — | — |

## 4. Output Layout

```
Q-ANPR/datasets/Qdataset_vehicles/
├── train/
│   ├── images/
│   └── instances_train.json
├── val/
│   ├── images/
│   └── instances_val.json
└── test/
    ├── images/
    └── instances_test.json
```

Each JSON is a valid COCO dataset with:
- `categories`: four entries for car, bus, truck, van (IDs 0–3).
- `images`: copied images under the split’s `images/` folder.
- `annotations`: remapped and filtered bounding boxes.
- `licenses` and `info`: populated with sensible defaults.

## 5. Architecture

A single standalone script:

```
tools/prepare_qdataset_vehicles.py
```

Responsibilities:
1. Parse CLI arguments.
2. Load each source COCO JSON.
3. Build per-source category-name-to-ID maps.
4. Transform annotations according to Section 3.
5. Assign new global image IDs and annotation IDs.
6. Split images into train/val/test using stratified sampling by dominant class.
7. Copy images into split folders.
8. Write split COCO JSONs.
9. Validate outputs and print statistics.

## 6. Data Flow

1. Read NOI COCO JSON and DETRAC COCO JSON.
2. For each source:
   - Map source category names to target names and IDs.
   - Filter annotations to keep only those belonging to the final vocabulary.
   - Drop images that have no remaining annotations.
3. Merge filtered images and annotations into a single pool.
4. Assign new sequential image IDs (`1..N`) and annotation IDs (`1..M`).
5. For each image, determine its dominant class by annotation count.
6. Perform stratified shuffle split:
   - 80% train, 10% val, 10% test.
   - Fixed random seed (`seed=42`).
   - Fallback to random assignment if stratification fails for a rare class.
7. For each split:
   - Copy images to `<split>/images/<basename>`.
   - Update `file_name` in each image record.
   - Write `<split>/instances_<split>.json`.
8. Validate outputs with `pycocotools` and report statistics.

## 7. CLI

```powershell
python tools/prepare_qdataset_vehicles.py `
  --noi Q-ANPR/datasets/YOLO26/Vehicles/N_O_1.v36i.coco `
  --detrac Q-ANPR/datasets/YOLO26/Vehicles/UA-DETRAC-DATASET-10K.v2-2024-11-14-3-48pm.coco `
  --output Q-ANPR/datasets/Qdataset_vehicles `
  --seed 42
```

Optional flags:
- `--copy` (default): copy images into output folders.
- `--symlink`: create symlinks instead of copies (useful for large datasets; Windows may require privileges).
- `--dry-run`: validate and print statistics without writing files or copying images.

## 8. Integration with Training

After dataset creation, update `exps/example/q_anpr/yolox_nano_vehicle.py`:

- Set `self.num_classes = 4`.
- Point `self.data_dir` to `Q-ANPR/datasets/Qdataset_vehicles`.
- Set `self.train_ann = "train/instances_train.json"`.
- Set `self.val_ann = "val/instances_val.json"`.
- Set `self.test_ann = "test/instances_test.json"`.
- Optionally override `get_dataset` / `get_eval_dataset` to load images from `train/images`, `val/images`, `test/images`, matching the plate experiment pattern.

## 9. Error Handling

- **Missing images:** warn, skip the annotation, and report the total skipped.
- **Empty annotations after filtering:** drop the image from the output entirely and report.
- **Unknown categories:** warn and skip annotations in unknown categories.
- **ID collisions:** always renumber image and annotation IDs globally; never trust source IDs.
- **Split failure:** if stratification cannot be satisfied, fall back to random shuffle split and warn.

## 10. Validation

After running the script:
- Load each split JSON with `pycocotools.coco.COCO` without errors.
- Verify that every `file_name` references an existing image file.
- Confirm category IDs are exactly {0, 1, 2, 3} with correct names.
- Print per-split image counts and per-class annotation counts.
- Optionally draw bounding boxes on a few sample images for visual spot-check.

## 11. Testing Plan

- Add a smoke test that runs `tools/prepare_qdataset_vehicles.py --dry-run` against the real sources and validates no exceptions.
- After dataset creation, run a quick COCO load test with `pycocotools`.
- Visually inspect a handful of images from each split to confirm correct class labels.

## 12. Decisions

| Decision | Choice |
|---|---|
| Output location | `Q-ANPR/datasets/Qdataset_vehicles` |
| Final class vocabulary | car, bus, truck, van |
| Class IDs | compact 0–3 |
| Split ratio | 80% train / 10% val / 10% test |
| Split strategy | stratified by dominant class, random seed 42 |
| Image handling | copy (default), symlink optional |
| ID handling | global renumbering |
| Script location | `tools/prepare_qdataset_vehicles.py` |
| Experiment update | `yolox_nano_vehicle.py` → `num_classes=4`, new paths |

## 13. Open Questions

None at design time.
