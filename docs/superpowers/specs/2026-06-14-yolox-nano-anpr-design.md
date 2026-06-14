# YOLOX-Nano ANPR Detector Design

**Date:** 2026-06-14  
**Topic:** yolox-nano-anpr  
**Status:** Draft (pending implementation plan)

## 1. Scope

Produce two ONNX object-detection models for an ANPR pipeline:

1. **Vehicle detector** — `YOLOX/models/yolox_nano_vehicle.onnx`  
   YOLOX-Nano initialized with official COCO-pretrained weights and exported to ONNX. Keeps all COCO classes so it can return cars, buses, trucks, motorcycles, etc.

2. **License-plate detector** — `YOLOX/models/yolox_nano_plate.onnx`  
   YOLOX-Nano fine-tuned on the Qdataset plate class only (class id `0`), then exported to ONNX at 640×640.

Also deliver:
- New Python 3.10 + CUDA training environment at `YOLOX/venv_yolox/`.
- Vehicle dataset converter (`YOLOX/tools/convert_qdataset_vehicle_to_coco.py`).
- Custom YOLOX experiment files (`YOLOX/exps/example/q_anpr/`).
- ONNX export helper (`YOLOX/tools/export_q_anpr_onnx.py`).
- ONNX inference verification script (`YOLOX/tools/verify_q_anpr_onnx.py`).

## 2. Requirements

### Functional
- Both models accept a fixed input of `[1, 3, 640, 640]`.
- Vehicle model output shape: `[1, 8400, 85]` (80 COCO class scores + 4 box regression values + 1 objectness).
- Plate model output shape: `[1, 8400, 6]` (1 class score + 4 box regression values + 1 objectness).
- Plate model class id is `0`, with no textual class name.
- Vehicle model retains every COCO class; post-processing filters may be applied by consumers.

### Non-functional
- Environment must be CUDA-capable for training and CPU-capable for inference.
- Training scripts must support reducing total epochs and saving checkpoints every 5th epoch for the plate model.
- ONNX export must use opset 11 for broad runtime compatibility.
- All new scripts must support `--help`.

## 3. Data

### Vehicle model
- Source: `Q-ANPR/datasets/Qdataset/` (YOLO format, classes `plate` and `vehicle`).
- The conversion script keeps only the `vehicle` class.
- Output COCO JSON is written under `YOLOX/datasets/qdataset_vehicle/annotations/`.
- Image files are referenced by relative path and may be symlinked or copied.

### Plate model
- Source: `PP-YOLOE-Detection/dataset/Qdataset_plate/annotations/instances_{train,val,test}.json`.
- Already plate-only COCO format (~143,811 training images).
- Images are located under `PP-YOLOE-Detection/dataset/Qdataset_plate/{train,valid,test}/images/`.

## 4. Architecture

```
YOLOX/
├── venv_yolox/                          # Python 3.10 + CUDA env
├── exps/example/q_anpr/
│   ├── yolox_nano_vehicle.py            # num_classes=80, no training
│   └── yolox_nano_plate.py              # num_classes=1, fine-tuned
├── tools/
│   ├── convert_qdataset_vehicle_to_coco.py
│   ├── export_q_anpr_onnx.py
│   └── verify_q_anpr_onnx.py
├── datasets/
│   └── qdataset_vehicle/                # generated COCO dataset
├── models/
│   ├── yolox_nano_vehicle.onnx
│   └── yolox_nano_plate.onnx
└── docs/superpowers/specs/
    └── 2026-06-14-yolox-nano-anpr-design.md
```

## 5. Data Flow

1. Convert Qdataset YOLO labels to vehicle-only COCO JSON.
2. Use existing Qdataset_plate COCO JSON for plate training.
3. Train plate model with `tools/train.py -f exps/example/q_anpr/yolox_nano_plate.py` using official `yolox_nano.pth` pretrained weights.
4. Export both models to ONNX at 640×640 with `tools/export_q_anpr_onnx.py`.
5. Verify both ONNX files with `tools/verify_q_anpr_onnx.py` on sample images.

## 6. Training Configuration

Both experiments inherit from `exps/default/yolox_nano.py` and override:
- `input_size = (640, 640)`
- `test_size = (640, 640)`
- `random_size = (15, 30)` (scaled for 640 input)

### Vehicle experiment
- `num_classes = 80`
- No training; only used for loading pretrained weights and ONNX export.

### Plate experiment
- `num_classes = 1`
- Default YOLOX-Nano hyperparameters unless the user reduces epochs.
- Adds `save_interval = 5` so checkpoints are saved every 5th epoch.
- Adds `max_epoch` override support via CLI or experiment variable.

## 7. ONNX Export

- Target input: `[1, 3, 640, 640]`.
- Opset 11.
- Output nodes preserve the native YOLOX decode head output.
- No dynamic axes.
- Script supports `--output-name`, `--batch-size` (ignored, fixed to 1), and `--opset`.

## 8. Verification

The verification script:
1. Loads both ONNX models with ONNX Runtime (CPU provider by default).
2. Preprocesses a sample image to 640×640.
3. Runs inference.
4. Decodes YOLOX outputs into bounding boxes.
5. Draws vehicle and plate detections.
6. Prints per-model output shape and sample detection count.

## 9. Error Handling

- Conversion script checks that every referenced image exists and logs skipped labels.
- Export script validates checkpoint paths and warns on shape mismatches.
- Verification script validates ONNX opset, input shape, and output dimensions; exits with a clear message on failure.

## 10. Testing Plan

1. Run vehicle COCO conversion and inspect JSON with `pycocotools`.
2. Smoke-test plate training for 2 epochs.
3. Export both models to ONNX.
4. Run verification script on a Qdataset test image.
5. Confirm both ONNX files run under ONNX Runtime CPU.

## 11. Decisions

| Decision | Choice |
|---|---|
| Backbone | YOLOX-Nano (depth=0.33, width=0.25, depthwise=True) |
| Input resolution | 640×640 |
| Vehicle model | COCO-pretrained, no fine-tuning |
| Plate model | Fine-tuned on Qdataset_plate plate-only COCO |
| Plate class | Numeric id `0` only |
| Environment | New `YOLOX/venv_yolox/`, Python 3.10, CUDA training / CPU inference |
| Epoch saving | Every 5th epoch for plate model |
| ONNX opset | 11 |
| Output location | `YOLOX/models/` |

## 12. Open Questions

None at design time.
