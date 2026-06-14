# YOLOX ANPR Project — Agent Instructions

## Project Purpose
This workspace trains and exports two YOLOX-Nano object detectors to ONNX for an ANPR pipeline:

1. `yolox_nano_vehicle.onnx` — COCO-pretrained vehicle detector (all COCO vehicle classes).
2. `yolox_nano_plate.onnx` — License-plate detector fine-tuned on the Qdataset plate class.

Both models use **640×640** input resolution and single-class or COCO-standard outputs.

## Environment
- Use the dedicated virtual environment at `YOLOX/venv_yolox/`.
- Python version: **3.10**.
- PyTorch must be CUDA-capable for training; deployment inference is CPU-compatible.

## Key Commands
Always run commands from the `YOLOX/` directory unless noted otherwise.

### Activate environment
Windows PowerShell:
```powershell
.\venv_yolox\Scripts\Activate.ps1
```

### Install / update dependencies
```powershell
pip install -r requirements.txt
pip install pycocotools onnx onnxruntime-gpu
```

### Convert Qdataset vehicle labels to COCO
```powershell
python tools/convert_qdataset_vehicle_to_coco.py
```

### Train plate detector
```powershell
python tools/train.py -f exps/example/q_anpr/yolox_nano_plate.py -d 1 -b 8 --fp16 -o -c models/yolox_nano.pth
```

### Export model to ONNX (640×640)
```powershell
python tools/export_q_anpr_onnx.py -f exps/example/q_anpr/yolox_nano_plate.py -c models/yolox_nano_plate_best.pth --output-name models/yolox_nano_plate.onnx
```

### Verify ONNX outputs
```powershell
python tools/verify_q_anpr_onnx.py --vehicle models/yolox_nano_vehicle.onnx --plate models/yolox_nano_plate.onnx --image Q-ANPR/datasets/Qdataset/test/images/<sample>.jpg
```

## Project Layout
```
YOLOX/
├── venv_yolox/                          # Python 3.10 + CUDA env
├── exps/example/q_anpr/                 # Custom experiment files
├── tools/                               # Conversion, export, verification scripts
├── models/                              # Final .onnx files and checkpoints
├── datasets/                            # COCO-format datasets (created by conversion scripts)
└── docs/superpowers/specs/              # Design specifications
```

## Coding Conventions
- Follow existing YOLOX code style (black-compatible formatting, 4-space indents).
- All new scripts must support `--help`.
- Use `pathlib.Path` for new path handling.
- Keep hardcoded paths minimal; accept CLI arguments with sensible defaults.
- Log progress with `print()` or `logging`; avoid silent failures.

## Safety Rules
- Never commit large model weights or datasets to git.
- Never commit secrets, API keys, or absolute user paths.
- Keep the new environment self-contained inside `YOLOX/venv_yolox/`.

## Useful References
- `YOLOX/docs/train_custom_data.md` — official custom training guide.
- `YOLOX/exps/default/yolox_nano.py` — base nano experiment.
- `PP-YOLOE-Detection/dataset/Qdataset_plate/annotations/` — existing plate-only COCO labels.
- `Q-ANPR/datasets/Qdataset/` — source YOLO-format dataset with `plate` and `vehicle` classes.
