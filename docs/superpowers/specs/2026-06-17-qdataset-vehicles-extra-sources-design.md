# YOLOX-Nano Vehicle Dataset — Adding Extra Sources Design

**Date:** 2026-06-17
**Topic:** qdataset-vehicles-extra-sources
**Status:** Draft (pending implementation plan)

## 1. Scope

Extend the existing `tools/prepare_qdataset_vehicles.py` pipeline so it can merge three additional COCO-format vehicle sources into `Q-ANPR/datasets/Qdataset_vehicles`, while preserving correct class mapping and a clean split strategy.

New sources to integrate:

- `Q-ANPR/datasets/YOLO26/Vehicles/augmented-truck.v1i.coco`
- `Q-ANPR/datasets/YOLO26/Vehicles/vehicle.v1i.coco`
- `Q-ANPR/datasets/YOLO26/Vehicles/vehicle.v1i.coco(1)`
- `Q-ANPR/datasets/YOLO26/Vehicles/Traffic_Classification_2023.v3i.coco`
- `Q-ANPR/datasets/YOLO26/Vehicles/Vehicle type.v4i.coco`
- `Q-ANPR/datasets/YOLO26/Vehicles/Vehicles.v2i.coco`

The existing sources remain required:

- `Q-ANPR/datasets/YOLO26/Vehicles/N_O_1.v36i.coco` (NOI)
- `Q-ANPR/datasets/YOLO26/Vehicles/UA-DETRAC-DATASET-10K.v2-2024-11-14-3-48pm.coco` (DETRAC)

## 2. Requirements

### Functional
- Accept the existing `--noi` and `--detrac` arguments.
- Accept a repeatable `--extra PATH` argument for each additional source.
- Apply source-specific class mappings for all sources.
- Skip annotations for classes outside the final four-class vocabulary.
- Drop images that have no remaining annotations.
- Preserve per-source split rules defined in Section 4.
- Merge all sources into a single `Qdataset_vehicles` output.
- Renumber image and annotation IDs globally within each output split.
- Copy images into `{train,val,test}/images/` with basename deduplication.
- Write `instances_train.json`, `instances_val.json`, `instances_test.json`.
- Support `--dry-run` to preview per-split counts without writing files.
- Print per-source and per-split statistics, including skipped annotations by reason.

### Non-functional
- Rerun from `YOLOX/` using the `venv_yolox` environment.
- Keep CLI arguments with `--help` support.
- Use `pathlib.Path` for path handling.
- Keep paths configurable; do not hardcode absolute paths in the script.
- Do not commit large datasets or model weights to git.

## 3. Class Mapping

Final vocabulary remains compact IDs:

| Class | ID |
|---|---|
| car | 0 |
| bus | 1 |
| truck | 2 |
| van | 3 |

### NOI mapping (unchanged)

| Source class | Target class | Target ID |
|---|---|---|
| `car` | car | 0 |
| `car_ahead` | car | 0 |
| `bus` | bus | 1 |
| `truck` | truck | 2 |
| all other NOI classes | drop | — |

### DETRAC mapping (unchanged)

| Source label | Resolved meaning | Target class | Target ID |
|---|---|---|---|
| `car` | car | car | 0 |
| `bus` | actually truck | truck | 2 |
| `van` | actually bus | bus | 1 |
| `truck` | actually van | van | 3 |
| all other DETRAC classes | drop | — |

### augmented-truck mapping

| Source class | Target class | Target ID |
|---|---|---|
| `truck` | truck | 2 |
| `augmented` (empty class marker) | drop | — |

### vehicle mapping

| Source class | Target class | Target ID |
|---|---|---|
| `car` | car | 0 |
| `Bus` | bus | 1 |
| `truck` | truck | 2 |
| `Motorcycle` | drop | — |
| `vehcle` | drop | — |
| `0` | drop | — |

### vehicle(1) mapping

| Source class | Target class | Target ID |
|---|---|---|
| `Car` | car | 0 |
| `Bus` | bus | 1 |
| `Truck` | truck | 2 |
| `Bicycle` | drop | — |
| `Motorbike` | drop | — |
| `bus-bicycle-motorbike-truck-car` (empty class marker) | drop | — |

### Traffic_Classification_2023 mapping

| Source class | Target class | Target ID |
|---|---|---|
| `car` | car | 0 |
| `truck` | truck | 2 |
| `van` | van | 3 |
| `cars` (empty class marker) | drop | — |
| `bicycle` | drop | — |
| `motorbike` | drop | — |
| `pedestrian` | drop | — |

### Vehicle type mapping

| Source class | Target class | Target ID |
|---|---|---|
| `bus` | bus | 1 |
| `cars` | car | 0 |
| `truck` | truck | 2 |
| `van` | van | 3 |
| `vehicle` (empty class marker) | drop | — |
| `ambulance` | drop | — |
| `fire truck` | drop | — |
| `jeepney` | drop | — |
| `motorcycle` | drop | — |

### Vehicles mapping

| Source class | Target class | Target ID |
|---|---|---|
| `bus` | bus | 1 |
| `car` | car | 0 |
| `truck` | truck | 2 |
| `van` | van | 3 |
| `ok` (empty class marker) | drop | — |
| `Rickshaw` | drop | — |
| `Tractor` | drop | — |
| `motorcycle` | drop | — |
| `plate no-` | drop | — |

## 4. Split Strategy

| Source | Train | Val | Test |
|---|---|---|---|
| NOI | 80% | 10% | 10% |
| DETRAC | merge source `train` + `valid`, then 80/10/10 | same | same |
| Extra source | Train | Val | Test |
|---|---|---|---|
| augmented-truck | source `train` | source `valid` | source `test` |
| vehicle | source `train` | source `valid` | source `test` |
| vehicle(1) | source `train` | source `valid` | source `test` |
| Traffic_Classification_2023 | source `train` | source `valid` | source `test` |
| Vehicle type | source `train` | source `valid` | source `test` |
| Vehicles | source `train` | source `valid` | source `test` |

NOI and combined DETRAC use stratified shuffle splitting by dominant class with fixed random seed 42, falling back to a non-stratified shuffle split if stratification is infeasible.

Extra sources preserve their own train/valid/test folders. The `valid` folder name is treated as the validation split.

## 5. Output Layout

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

The output directory is overwritten on each run.

## 6. Architecture

A single updated standalone script:

```
tools/prepare_qdataset_vehicles.py
```

Responsibilities:
1. Parse CLI arguments including repeatable `--extra` paths.
2. Resolve each extra source by directory name to a built-in mapping.
3. Load and remap each source according to its mapping.
4. Apply per-source split rules to produce train/val/test image/annotation pools.
5. Merge pools split-by-split.
6. Renumber IDs globally within each split.
7. Copy images with basename deduplication.
8. Write split COCO JSONs.
9. Validate outputs and print statistics.

## 7. Data Flow

1. Load NOI COCO JSON, remap, filter, then split 80/10/10.
2. Load DETRAC `train` and `valid` COCO JSONs separately, remap, filter, merge, then split 80/10/10.
3. For each `--extra` source:
   - Discover `_annotations.coco.json` under `train/`, `valid/` (or `val/`), and `test/`.
   - Remap and filter annotations.
   - Append images and annotations to the matching output split pool.
4. Within each split pool, renumber image IDs and annotation IDs sequentially starting at 1.
5. For each split:
   - Copy images to `<split>/images/<unique_basename>`.
   - Update `file_name` in each image record.
   - Write `<split>/instances_<split>.json`.
6. Validate outputs with `pycocotools` and report statistics.

## 8. CLI

```powershell
python tools/prepare_qdataset_vehicles.py `
  --noi Q-ANPR/datasets/YOLO26/Vehicles/N_O_1.v36i.coco `
  --detrac Q-ANPR/datasets/YOLO26/Vehicles/UA-DETRAC-DATASET-10K.v2-2024-11-14-3-48pm.coco `
  --extra Q-ANPR/datasets/YOLO26/Vehicles/augmented-truck.v1i.coco `
  --extra Q-ANPR/datasets/YOLO26/Vehicles/vehicle.v1i.coco `
  --extra "Q-ANPR/datasets/YOLO26/Vehicles/vehicle.v1i.coco(1)" `
  --extra Q-ANPR/datasets/YOLO26/Vehicles/Traffic_Classification_2023.v3i.coco `
  --extra "Q-ANPR/datasets/YOLO26/Vehicles/Vehicle type.v4i.coco" `
  --extra Q-ANPR/datasets/YOLO26/Vehicles/Vehicles.v2i.coco `
  --output Q-ANPR/datasets/Qdataset_vehicles `
  --seed 42
```

Optional flags:
- `--dry-run`: validate and print statistics without writing files or copying images.
- `--symlink`: create symlinks instead of copying images.

## 9. Error Handling

- **Unknown extra directory name:** print a warning listing known names and skip that source.
- **Missing source split folder:** if a required split folder (train/valid/test) is missing for an extra source, print a warning and skip only that split.
- **Missing images:** warn, skip the image and its annotations, and report the total skipped.
- **Empty annotations after filtering:** drop the image from the output entirely.
- **Unknown categories:** warn and skip annotations.
- **ID collisions:** always renumber within each split; never trust source IDs.
- **Empty output split:** raise an error if any output split ends up with zero images.

## 10. Validation

After running the script:
- Load each split JSON with `pycocotools.coco.COCO` without errors.
- Verify every `file_name` references an existing image file.
- Confirm category IDs are exactly `{0, 1, 2, 3}` with correct names.
- Print per-split image counts and per-class annotation counts.

## 11. Testing Plan

- Run `tools/prepare_qdataset_vehicles.py --dry-run` against the real sources and confirm expected source/split counts.
- Run the full command and validate each split JSON with `pycocotools`.
- Spot-check a few images from each split for correct class labels.

## 12. Decisions

| Decision | Choice |
|---|---|
| Output location | `Q-ANPR/datasets/Qdataset_vehicles` (overwrite) |
| Final class vocabulary | car, bus, truck, van |
| Class IDs | compact 0–3 |
| NOI split | 80/10/10 stratified by dominant class |
| DETRAC split | merge train+valid, then 80/10/10 stratified by dominant class |
| Extra source splits | preserve source train/valid/test |
| Extra source discovery | built-in mapping by directory name |
| Image handling | copy (default), symlink optional |
| ID handling | global renumbering within each split |
| Skip policy | drop motorcycle, bicycle, empty/unmapped classes |

## 13. Open Questions

None at design time.
