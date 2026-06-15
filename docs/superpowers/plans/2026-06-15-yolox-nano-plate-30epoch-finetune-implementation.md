# YOLOX-Nano Plate Detector 30-Epoch Fine-Tune Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Resume plate-detector fine-tuning to epoch 30, export the best checkpoint to ONNX, verify it, and document the command.

**Architecture:** Reuse the existing `exps/example/q_anpr/yolox_nano_plate.py` experiment and `train_plate.ps1` helper. Launch YOLOX training with `--resume` from the existing best checkpoint, run to epoch 30, then export and verify the resulting ONNX model.

**Tech Stack:** Python 3.10, PyTorch 2.0.1+cu118, YOLOX, ONNX/ONNX Runtime, OpenCV, pycocotools.

---

## File Layout

| File | Responsibility |
|---|---|
| `YOLOX/exps/example/q_anpr/yolox_nano_plate.py` | Existing experiment; no changes expected |
| `YOLOX/train_plate.ps1` | Existing helper; no changes expected |
| `YOLOX/tools/export_q_anpr_onnx.py` | Existing export wrapper; no changes expected |
| `YOLOX/tools/verify_q_anpr_onnx.py` | Existing verification script; no changes expected |
| `YOLOX/tools/inference_vehicle_plate.py` | Existing cascaded inference script; no changes expected |
| `YOLOX/YOLOX_outputs/yolox_nano_plate/best_ckpt.pth` | Existing resume source |
| `YOLOX/models/yolox_nano_plate.onnx` | Exported model (overwrite) |
| `YOLOX/AGENTS.md` | Add resume-to-30-epochs command |

---

## Task 1: Inspect existing checkpoint

**Files:**
- Read: `YOLOX/YOLOX_outputs/yolox_nano_plate/best_ckpt.pth`

- [ ] **Step 1: Verify checkpoint metadata**

Run:
```powershell
.\venv_yolox\Scripts\Activate.ps1
python -c "
import torch
ckpt = torch.load('YOLOX_outputs/yolox_nano_plate/best_ckpt.pth', map_location='cpu', weights_only=False)
print('keys:', list(ckpt.keys()))
print('start_epoch:', ckpt.get('start_epoch'))
print('best_ap:', ckpt.get('best_ap'))
print('curr_ap:', ckpt.get('curr_ap'))
print('has optimizer:', 'optimizer' in ckpt)
print('has model:', 'model' in ckpt)
"
```

Expected output: keys include `start_epoch`, `model`, `optimizer`, `best_ap`, `curr_ap`; `start_epoch` is `1`; `best_ap` around `0.54`.

---

## Task 2: Resume training to epoch 30

**Files:**
- Modify: none (existing experiment remains unchanged)
- Output: `YOLOX/YOLOX_outputs/yolox_nano_plate/*.pth`

- [ ] **Step 1: Launch resumed training**

Run from the `YOLOX/` directory:
```powershell
.\venv_yolox\Scripts\Activate.ps1
$env:PYTHONPATH = 'C:\Users\Maxim\source\repos\querion\YOLOX'
$env:PATH = 'C:\Users\Maxim\source\repos\querion\YOLOX\venv_yolox\Scripts;' + $env:PATH
python tools/train.py -f exps/example/q_anpr/yolox_nano_plate.py -d 1 -b 128 --fp16 -o -c YOLOX_outputs/yolox_nano_plate/best_ckpt.pth --resume --start_epoch 2 max_epoch 30
```

Expected: training resumes at epoch 2/30 and proceeds to epoch 30. This will take several hours.

- [ ] **Step 2: Verify training completed**

After the command finishes, confirm the following files exist:
```powershell
Get-ChildItem YOLOX_outputs/yolox_nano_plate/*.pth | Select-Object Name, Length, LastWriteTime
```

Expected: `best_ckpt.pth`, `last_epoch_ckpt.pth`, `latest_ckpt.pth`, and `epoch_5_ckpt.pth` through `epoch_30_ckpt.pth` exist.

- [ ] **Step 3: Note final validation AP**

Read the last lines of the training log or tensorboard:
```powershell
Get-Content YOLOX_outputs/yolox_nano_plate/train_log.txt -Tail 30
```

Expected: final AP/AP50 values are higher than the previous best AP 54.08 / AP50 88.5.

---

## Task 3: Export best checkpoint to ONNX

**Files:**
- Read: `YOLOX/YOLOX_outputs/yolox_nano_plate/best_ckpt.pth`
- Create/overwrite: `YOLOX/models/yolox_nano_plate.onnx`

- [ ] **Step 1: Export model**

Run:
```powershell
.\venv_yolox\Scripts\Activate.ps1
$env:PYTHONPATH = 'C:\Users\Maxim\source\repos\querion\YOLOX'
python tools/export_q_anpr_onnx.py -f exps/example/q_anpr/yolox_nano_plate.py -c YOLOX_outputs/yolox_nano_plate/best_ckpt.pth --output-name models/yolox_nano_plate.onnx
```

Expected: `generated onnx model named models/yolox_nano_plate.onnx` (and simplifier message if not `--no-onnxsim`).

- [ ] **Step 2: Validate ONNX shapes**

Run:
```powershell
.\venv_yolox\Scripts\Activate.ps1
python -c "
import onnx
m = onnx.load('models/yolox_nano_plate.onnx')
print('inputs:', [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print('outputs:', [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])
"
```

Expected: input `[1, 3, 640, 640]`, output `[1, 8400, 6]`.

---

## Task 4: Verify ONNX on a sample image

**Files:**
- Read: `YOLOX/models/yolox_nano_plate.onnx`
- Read: a sample image from `Q-ANPR/datasets/Qdataset/test/images/`
- Create: `YOLOX/verify_output_30ep.jpg`

- [ ] **Step 1: Pick a test image and run verification**

Run:
```powershell
.\venv_yolox\Scripts\Activate.ps1
$env:PYTHONPATH = 'C:\Users\Maxim\source\repos\querion\YOLOX'
python tools/verify_q_anpr_onnx.py --vehicle models/yolox_nano_vehicle.onnx --plate models/yolox_nano_plate.onnx --image Q-ANPR/datasets/Qdataset/test/images/<sample>.jpg --output verify_output_30ep.jpg
```

Replace `<sample>.jpg` with an actual filename from the test set.

Expected output: prints `vehicle output shape: (1, 8400, 85)`, `plate output shape: (1, 8400, 6)`, detection counts, and `saved visualization to verify_output_30ep.jpg`.

---

## Task 5: Run cascaded vehicle→plate inference

**Files:**
- Read: `YOLOX/models/yolox_nano_vehicle.onnx`
- Read: `YOLOX/models/yolox_nano_plate.onnx`
- Create: `YOLOX/vehicle_plate_result_30ep.jpg`

- [ ] **Step 1: Run cascaded inference on the same sample image**

Run:
```powershell
.\venv_yolox\Scripts\Activate.ps1
$env:PYTHONPATH = 'C:\Users\Maxim\source\repos\querion\YOLOX'
python tools/inference_vehicle_plate.py --image Q-ANPR/datasets/Qdataset/test/images/<sample>.jpg --output vehicle_plate_result_30ep.jpg
```

Expected output: prints detected vehicles with plates and saves `vehicle_plate_result_30ep.jpg`.

---

## Task 6: Update AGENTS.md

**Files:**
- Modify: `YOLOX/AGENTS.md`

- [ ] **Step 1: Add the resume-to-30-epochs command**

Insert a new subsection under the existing plate training section in `AGENTS.md`:

```markdown
### Resume plate detector training to 30 epochs

If a checkpoint already exists from a smoke test, resume and continue to 30 epochs:

```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
$env:PATH="C:\Users\Maxim\source\repos\querion\YOLOX\venv_yolox\Scripts;$env:PATH"
python tools/train.py -f exps/example/q_anpr/yolox_nano_plate.py -d 1 -b 128 --fp16 -o -c YOLOX_outputs/yolox_nano_plate/best_ckpt.pth --resume --start_epoch 2 max_epoch 30
```
```

- [ ] **Step 2: Commit**

```bash
git add docs/superpowers/specs/2026-06-15-yolox-nano-plate-30epoch-finetune-design.md
git add docs/superpowers/plans/2026-06-15-yolox-nano-plate-30epoch-finetune-implementation.md
git add AGENTS.md
git commit -m "docs: add 30-epoch plate fine-tune plan and resume command"
```

---

## Self-Review

### Spec coverage
- ✅ Resume from existing checkpoint — Task 2
- ✅ Train to epoch 30 — Task 2
- ✅ Keep existing experiment settings — no changes required
- ✅ Export best checkpoint to ONNX — Task 3
- ✅ Verify ONNX shapes and run inference — Task 4
- ✅ Run cascaded vehicle→plate inference — Task 5
- ✅ Update AGENTS.md — Task 6

### Placeholder scan
- No TBD/TODO/fill-in-details found.
- Every command includes exact flags and expected output.
- Sample image placeholder `<sample>.jpg` is acceptable because the actual filename depends on the local test set.

### Type consistency
- Checkpoint key names (`best_ckpt.pth`, etc.) match the existing project layout.
- ONNX input/output shapes match the original design (640×640, 1 class).

No issues found.
