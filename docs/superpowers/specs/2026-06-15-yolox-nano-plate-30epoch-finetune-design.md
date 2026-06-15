# YOLOX-Nano Plate Detector 30-Epoch Fine-Tune Design

**Date:** 2026-06-15
**Topic:** yolox-nano-plate-30epoch-finetune
**Status:** Draft (pending implementation plan)

## 1. Scope

Resume fine-tuning the existing `yolox_nano_plate` detector from its current checkpoint and continue until **epoch 30**, then export the best checkpoint to ONNX and verify it on a sample image.

The existing checkpoint (`YOLOX_outputs/yolox_nano_plate/best_ckpt.pth`) was produced by a short smoke-test run and reached AP 54.08 / AP50 88.5 on validation after only one effective epoch. Extending to 30 epochs should materially improve plate-detection quality while keeping training time reasonable.

## 2. Requirements

### Functional
- Resume training from the existing YOLOX checkpoint (optimizer + model state + EMA).
- Train for a total of 30 epochs.
- Keep all current experiment settings: `num_classes=1`, 640×640 input/output, batch size 128, FP16, Windows-compatible workers.
- Preserve the existing save-every-5-epochs hook and best/last checkpoint behavior.
- After training, export the best checkpoint to `models/yolox_nano_plate.onnx`.
- Run ONNX verification and cascaded vehicle→plate inference on a sample test image.

### Non-functional
- Use the existing `venv_yolox` Python 3.10 + CUDA 11.8 environment.
- Use the provided `train_plate.ps1` helper or equivalent manual command that sets `PYTHONPATH` and `ninja` PATH correctly.
- Do not commit model weights or ONNX files.
- Update AGENTS.md with the resume-to-30-epochs command.

## 3. Data

- Training/validation source: `PP-YOLOE-Detection/dataset/Qdataset_plate/`
- Training annotation: `instances_train.json` (~143k images)
- Validation annotation: `instances_val.json` (~21k images)
- Already in COCO format; no conversion needed.

## 4. Architecture

No code changes to model architecture. Reuse:

- `exps/example/q_anpr/yolox_nano_plate.py` — custom experiment (single-class YOLOX-Nano).
- `yolox/core/Trainer` — upstream trainer, resumed via `--resume` and `-c` checkpoint path.
- Custom `PlateTrainer` override in the experiment handles evaluation every 5 epochs and saves epoch checkpoints at multiples of 5.

## 5. Data Flow

1. Verify existing checkpoint state (epoch, best AP, keys).
2. Launch training with `--resume -c YOLOX_outputs/yolox_nano_plate/best_ckpt.pth --start_epoch 2 max_epoch 30`.
3. Trainer loads model, optimizer, EMA, and starts from epoch 2.
4. Every 5 epochs, run COCO evaluation and save an epoch checkpoint.
5. At completion, `best_ckpt.pth` reflects the highest AP across all 30 epochs.
6. Export `best_ckpt.pth` to `models/yolox_nano_plate.onnx`.
7. Verify ONNX shape and run inference on a sample Qdataset test image.

## 6. Training Configuration

Inherited from `exps/example/q_anpr/yolox_nano_plate.py`:

| Parameter | Value |
|---|---|
| `num_classes` | 1 |
| `input_size` / `test_size` | (640, 640) |
| `random_size` | (15, 25) |
| `max_epoch` | 30 (overridden via CLI) |
| `warmup_epochs` | 5 |
| `no_aug_epochs` | 15 |
| `eval_interval` | 5 |
| `data_num_workers` | 4 |
| `persistent_workers` | False |
| Batch size | 128 |
| Mixed precision | `--fp16` |
| GPU memory occupy | `--occupy` (`-o`) |

The resume command:

```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
$env:PATH="C:\Users\Maxim\source\repos\querion\YOLOX\venv_yolox\Scripts;$env:PATH"
python tools/train.py -f exps/example/q_anpr/yolox_nano_plate.py -d 1 -b 128 --fp16 -o -c YOLOX_outputs/yolox_nano_plate/best_ckpt.pth --resume --start_epoch 2 max_epoch 30
```

Equivalent via helper script (splatting):

```powershell
.\train_plate.ps1 max_epoch 30 resume True start_epoch 2 ckpt YOLOX_outputs/yolox_nano_plate/best_ckpt.pth
```

## 7. Checkpoint Management

- `best_ckpt.pth` — highest validation AP across epochs 2–30.
- `last_epoch_ckpt.pth` — state after epoch 30.
- `latest_ckpt.pth` — alias updated each epoch.
- `epoch_{5,10,15,20,25,30}_ckpt.pth` — saved by the custom `PlateTrainer.after_epoch` hook every 5 epochs (when `rank == 0`).

## 8. ONNX Export

After training completes, export the best checkpoint:

```powershell
$env:PYTHONPATH="C:\Users\Maxim\source\repos\querion\YOLOX"
python tools/export_q_anpr_onnx.py -f exps/example/q_anpr/yolox_nano_plate.py -c YOLOX_outputs/yolox_nano_plate/best_ckpt.pth --output-name models/yolox_nano_plate.onnx
```

Expected shapes:
- Input: `[1, 3, 640, 640]`
- Output: `[1, 8400, 6]`

## 9. Verification

1. Inspect ONNX input/output shapes with a short Python snippet.
2. Run `tools/verify_q_anpr_onnx.py` on a Qdataset test image:
   ```powershell
   python tools/verify_q_anpr_onnx.py --vehicle models/yolox_nano_vehicle.onnx --plate models/yolox_nano_plate.onnx --image Q-ANPR/datasets/Qdataset/test/images/<sample>.jpg --output verify_output_30ep.jpg
   ```
3. Run cascaded inference:
   ```powershell
   python tools/inference_vehicle_plate.py --image Q-ANPR/datasets/Qdataset/test/images/<sample>.jpg --output vehicle_plate_result_30ep.jpg
   ```
4. Compare validation AP with the previous 1-epoch result (AP 54.08 / AP50 88.5) and log improvement.

## 10. Error Handling

- If `--resume` fails because the checkpoint lacks optimizer state, fall back to treating the checkpoint as pretrained weights only (omit `--resume`, keep `-c`).
- If training is interrupted, re-run the same command; it will resume from `latest_ckpt.pth` if available.
- If evaluation fails with Ninja/C++ extension errors, ensure `venv_yolox\Scripts` is in `PATH`.

## 11. Testing Plan

1. Confirm checkpoint metadata (epoch, AP, keys).
2. Launch resume training to epoch 30.
3. Monitor first few epochs for loss decrease and no NaNs.
4. After completion, note final validation AP.
5. Export ONNX and confirm shapes.
6. Run verification and cascaded inference scripts.

## 12. Decisions

| Decision | Choice |
|---|---|
| Resume source | `YOLOX_outputs/yolox_nano_plate/best_ckpt.pth` |
| Total epochs | 30 |
| Batch size | 128 |
| Mixed precision | Yes (`--fp16`) |
| Start epoch | 2 (existing checkpoint ends at epoch 1) |
| Eval interval | Every 5 epochs (unchanged) |
| Export source | `best_ckpt.pth` |
| Output ONNX | `models/yolox_nano_plate.onnx` (overwrite) |

## 13. Open Questions

None at design time.
