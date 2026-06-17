# YOLOX ANPR Project — Agent Instructions

## Project Purpose
This workspace trains and exports two YOLOX-Nano object detectors to ONNX for an ANPR pipeline:

1. `yolox_nano_vehicle.onnx` — COCO-pretrained vehicle detector (all COCO vehicle classes).
2. `yolox_nano_plate.onnx` — License-plate detector fine-tuned on the Qdataset plate class.

Both models use **640×640** input resolution and single-class or COCO-standard outputs.

## Dataset Preparation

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
pip install -r requirements_anpr.txt
```

### Important: PYTHONPATH on Windows
When running YOLOX tools directly (not as `python -m`), add the repo root to `PYTHONPATH`:
```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
```

### Train plate detector (Windows helper)
Run the provided PowerShell helper from the `YOLOX/` directory. It sets `PYTHONPATH` and adds `ninja.exe` to `PATH`:
```powershell
.\train_plate.ps1
```

Override epochs or batch size via splatting:
```powershell
.\train_plate.ps1 max_epoch 50
```

### Train plate detector (manual)
Default 300 epochs, batch 128:
```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
$env:PATH="C:\Users\Maxim\source\repos\querion\YOLOX\venv_yolox\Scripts;$env:PATH"
python tools/train.py -f exps/example/q_anpr/yolox_nano_plate.py -d 1 -b 128 --fp16 -o -c models/yolox_nano.pth
```

Override epochs (e.g. smoke test):
```powershell
python tools/train.py -f exps/example/q_anpr/yolox_nano_plate.py -d 1 -b 128 --fp16 -o -c models/yolox_nano.pth max_epoch 10
```

### Resume plate detector training to 30 epochs
If a checkpoint already exists from a smoke test, resume and continue to 30 epochs. Batch 128 may OOM on a 24 GB GPU; use batch 64 if you see CUDA out-of-memory errors:
```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
$env:PATH="C:\Users\Maxim\source\repos\querion\YOLOX\venv_yolox\Scripts;$env:PATH"
python tools/train.py -f exps/example/q_anpr/yolox_nano_plate.py -d 1 -b 64 --fp16 -o -c YOLOX_outputs/yolox_nano_plate/latest_ckpt.pth --resume --start_epoch 7 max_epoch 30
```

### Train vehicle detector
Train for 50 epochs, batch 128, from the official YOLOX-Nano pretrained weights. Use batch 64 if you see CUDA out-of-memory errors:
```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
$env:PATH="C:\Users\Maxim\source\repos\querion\YOLOX\venv_yolox\Scripts;$env:PATH"
python tools/train.py -f exps/example/q_anpr/yolox_nano_vehicle.py -d 1 -b 128 --fp16 -o -c models/yolox_nano.pth max_epoch 50
```

Override epochs for a smoke test:
```powershell
python tools/train.py -f exps/example/q_anpr/yolox_nano_vehicle.py -d 1 -b 128 --fp16 -o -c models/yolox_nano.pth max_epoch 5
```

### Speed tips
- The experiment uses `data_num_workers=4` with `persistent_workers=False` for stable Windows spawn-based multiprocessing.
- `yolox/data/samplers.py` was patched so `InfiniteSampler` yields plain Python `int` indices (Windows spawn cannot pass 0-dim torch tensors to workers).
- `yolox/layers/__init__.py` was patched to skip JIT-compiled `fast_cocoeval` on Windows and fall back to pure-Python `pycocotools` COCOeval.
- Validation runs every 5 epochs (`eval_interval=5`) because the validation set is ~21k images.
- Caching is not enabled by default; 143k × 640×640 images need too much RAM for this machine.

**Note:** If evaluation fails with `RuntimeError: Ninja is required to load C++ extensions`, ensure `venv_yolox\Scripts` is in your `PATH` so `ninja.exe` is found. The `train_plate.ps1` helper does this automatically.

### Export models to ONNX (640×640)
Vehicle (COCO-pretrained):
```powershell
python tools/export_q_anpr_onnx.py -f exps/example/q_anpr/yolox_nano_vehicle.py -c models/yolox_nano.pth --output-name models/yolox_nano_vehicle.onnx
```

Plate (fine-tuned):
```powershell
python tools/export_q_anpr_onnx.py -f exps/example/q_anpr/yolox_nano_plate.py -c YOLOX_outputs/yolox_nano_plate/latest_ckpt.pth --output-name models/yolox_nano_plate.onnx
```

### Verify ONNX outputs
```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python tools/verify_q_anpr_onnx.py --vehicle models/yolox_nano_vehicle.onnx --plate models/yolox_nano_plate.onnx --image Q-ANPR/datasets/Qdataset/test/images/<sample>.jpg --output verify_output.jpg
```

### Cascaded vehicle → plate inference
```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python tools/inference_vehicle_plate.py --image Q-ANPR/datasets/Qdataset/test/images/<sample>.jpg --output vehicle_plate_result.jpg
```

## Project Layout
```
YOLOX/
├── venv_yolox/                          # Python 3.10 + CUDA env
├── exps/example/q_anpr/                 # Custom experiment files
├── tools/                               # Conversion, export, verification, inference scripts
│   ├── export_q_anpr_onnx.py
│   ├── verify_q_anpr_onnx.py
│   ├── inference_vehicle_plate.py
│   └── q_anpr_onnx_utils.py
├── models/                              # Final .onnx files and checkpoints
│   ├── yolox_nano_vehicle.onnx
│   ├── yolox_nano_plate.onnx
│   └── yolox_nano.pth                   # official pretrained weights (not committed)
├── YOLOX_outputs/                       # training artifacts (not committed)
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

## Known Issues / Workarounds
- **ONNX preprocessing must NOT divide by 255.** `tools/q_anpr_onnx_utils.py::preprocess` returns raw 0-255 pixel values (matching `ValTransform`/`preproc`). `postprocess` accepts a `scale` argument to rescale boxes back to original image coordinates.
- **Windows multiprocessing:** Never use `persistent_workers=True`; it hangs/deadlocks with PyTorch spawn. Keep `data_num_workers=4` and `persistent_workers=False`.
- **Plate-only class id:** The plate model is single class with COCO-style category id `0` (no textual class name).
- **Plate model accuracy:** The `yolox_nano_plate.onnx` was exported from a 30-epoch checkpoint and reached AP 69.55 / AP50 96.4 on validation.
