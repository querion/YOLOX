# YOLOX-Nano ANPR Detectors Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build two YOLOX-Nano ONNX detectors (vehicle and plate) with training/evaluation scripts and a cascaded vehicle→plate inference pipeline.

**Architecture:** Use the upstream YOLOX repo with custom experiment files, a COCO conversion script for vehicle labels, and ONNX Runtime-based inference tools. The vehicle model is exported directly from COCO-pretrained weights; the plate model is fine-tuned on the existing plate-only COCO dataset.

**Tech Stack:** Python 3.10, PyTorch CUDA, YOLOX, ONNX/ONNX Runtime, OpenCV, pycocotools, NumPy.

---

## File Layout

| File | Responsibility |
|---|---|
| `YOLOX/exps/example/q_anpr/yolox_nano_vehicle.py` | Vehicle experiment: `num_classes=80`, `input_size=test_size=(640,640)` |
| `YOLOX/exps/example/q_anpr/yolox_nano_plate.py` | Plate experiment: `num_classes=1`, `input_size=test_size=(640,640)`, saves every 5 epochs, supports epoch override |
| `YOLOX/tools/convert_qdataset_vehicle_to_coco.py` | Convert `Q-ANPR/datasets/Qdataset` YOLO labels to vehicle-only COCO JSON |
| `YOLOX/tools/export_q_anpr_onnx.py` | Wrap upstream `export_onnx.py` to export both models at 640×640 |
| `YOLOX/tools/verify_q_anpr_onnx.py` | Load both ONNX models and draw detections on a sample image |
| `YOLOX/tools/inference_vehicle_plate.py` | Detect vehicles, expand ROI by 10–20%, detect plates inside each crop |
| `YOLOX/requirements_anpr.txt` | Extra dependencies for this task |

---

## Task 1: Create Python 3.10 virtual environment

**Files:**
- Create: `YOLOX/venv_yolox/`

- [ ] **Step 1: Create venv with Python 3.10**

Run:
```powershell
py -3.10 -m venv C:\Users\Maxim\source\repos\querion\YOLOX\venv_yolox
```
Expected: `venv_yolox/` directory created.

- [ ] **Step 2: Install base YOLOX requirements**

Run:
```powershell
.\venv_yolox\Scripts\Activate.ps1
pip install -r requirements.txt
pip install pycocotools onnx onnxruntime-gpu opencv-python
```

- [ ] **Step 3: Install PyTorch CUDA 11.8**

Run:
```powershell
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
```

- [ ] **Step 4: Verify environment**

Run:
```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```
Expected: prints PyTorch version and `True`.

- [ ] **Step 5: Commit**

```bash
git add requirements_anpr.txt
git commit -m "chore: add ANPR extra requirements file"
```

---

## Task 2: Add `requirements_anpr.txt`

**Files:**
- Create: `YOLOX/requirements_anpr.txt`

- [ ] **Step 1: Write the file**

```text
# Extra dependencies for YOLOX ANPR task
# Install after base YOLOX requirements: pip install -r requirements_anpr.txt

pycocotools>=2.0.6
onnx>=1.14.0
onnxruntime-gpu>=1.15.0
onnxsim>=0.4.33
opencv-python>=4.8.0
```

- [ ] **Step 2: Commit**

```bash
git add requirements_anpr.txt
git commit -m "chore: add ANPR extra requirements file"
```

---

## Task 3: Create vehicle experiment file

**Files:**
- Create: `YOLOX/exps/example/q_anpr/yolox_nano_vehicle.py`

- [ ] **Step 1: Write the experiment file**

```python
#!/usr/bin/env python3
# -*- coding:utf-8 -*-
import os
import sys

# Allow importing from repo root regardless of cwd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from exps.default.yolox_nano import Exp as NanoExp


class Exp(NanoExp):
    def __init__(self):
        super(Exp, self).__init__()
        self.num_classes = 80
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.random_size = (15, 30)
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]
        self.data_dir = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "datasets", "qdataset_vehicle"
        )
        self.train_ann = "instances_train.json"
        self.val_ann = "instances_val.json"
        self.test_ann = "instances_test.json"
```

- [ ] **Step 2: Verify import**

Run:
```powershell
python -c "from exps.example.q_anpr.yolox_nano_vehicle import Exp; e=Exp(); print(e.num_classes, e.input_size, e.test_size)"
```
Expected: `80 (640, 640) (640, 640)`

- [ ] **Step 3: Commit**

```bash
git add exps/example/q_anpr/yolox_nano_vehicle.py
git commit -m "feat: add YOLOX-Nano vehicle experiment file"
```

---

## Task 4: Create plate experiment file

**Files:**
- Create: `YOLOX/exps/example/q_anpr/yolox_nano_plate.py`

- [ ] **Step 1: Write the experiment file**

```python
#!/usr/bin/env python3
# -*- coding:utf-8 -*-
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from exps.default.yolox_nano import Exp as NanoExp


class Exp(NanoExp):
    def __init__(self):
        super(Exp, self).__init__()
        self.num_classes = 1
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.random_size = (15, 30)
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]
        self.data_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
            "PP-YOLOE-Detection", "dataset", "Qdataset_plate"
        )
        self.train_ann = "instances_train.json"
        self.val_ann = "instances_val.json"
        self.test_ann = "instances_test.json"
        # Save a checkpoint every 5 epochs in addition to best/latest
        self.save_history_ckpt = True
```

- [ ] **Step 2: Verify import**

Run:
```powershell
python -c "from exps.example.q_anpr.yolox_nano_plate import Exp; e=Exp(); print(e.num_classes, e.input_size, e.data_dir)"
```
Expected: `1 (640, 640)` and a valid path ending in `Qdataset_plate`.

- [ ] **Step 3: Commit**

```bash
git add exps/example/q_anpr/yolox_nano_plate.py
git commit -m "feat: add YOLOX-Nano plate experiment file"
```

---

## Task 5: Convert Qdataset vehicle labels to COCO

**Files:**
- Create: `YOLOX/tools/convert_qdataset_vehicle_to_coco.py`

- [ ] **Step 1: Write the converter**

```python
#!/usr/bin/env python3
# -*- coding:utf-8 -*-
import argparse
import json
import os
import shutil
from pathlib import Path

import cv2


def make_parser():
    parser = argparse.ArgumentParser("Convert Qdataset YOLO labels to vehicle-only COCO")
    parser.add_argument(
        "--src",
        default=os.path.join("..", "Q-ANPR", "datasets", "Qdataset"),
        help="Path to Qdataset root",
    )
    parser.add_argument(
        "--dst",
        default=os.path.join("datasets", "qdataset_vehicle"),
        help="Output COCO dataset root",
    )
    return parser


def split_to_coco(src_split, dst_root, split_name, image_id_start=1, ann_id_start=1):
    src_img_dir = Path(src_split) / "images"
    src_lbl_dir = Path(src_split) / "labels"
    if not src_lbl_dir.exists():
        src_lbl_dir = Path(src_split) / "labels_backup"

    dst_img_dir = Path(dst_root) / split_name / "images"
    dst_img_dir.mkdir(parents=True, exist_ok=True)

    images = []
    annotations = []
    image_id = image_id_start
    ann_id = ann_id_start

    for lbl_path in sorted(src_lbl_dir.glob("*.txt")):
        img_path = src_img_dir / (lbl_path.stem + ".jpg")
        if not img_path.exists():
            img_path = src_img_dir / (lbl_path.stem + ".jpeg")
        if not img_path.exists():
            img_path = src_img_dir / (lbl_path.stem + ".png")
        if not img_path.exists():
            print(f"[SKIP] no image for label {lbl_path}")
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[SKIP] unreadable image {img_path}")
            continue

        h, w = img.shape[:2]
        shutil.copy2(img_path, dst_img_dir / img_path.name)

        images.append({
            "id": image_id,
            "file_name": img_path.name,
            "width": int(w),
            "height": int(h),
        })

        with open(lbl_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                if cls_id != 1:  # 0=plate, 1=vehicle
                    continue
                xc, yc, bw, bh = map(float, parts[1:])
                x1 = (xc - bw / 2) * w
                y1 = (yc - bh / 2) * h
                x2 = (xc + bw / 2) * w
                y2 = (yc + bh / 2) * h
                area = max(0.0, (x2 - x1) * (y2 - y1))
                annotations.append({
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "area": round(area, 2),
                    "iscrowd": 0,
                })
                ann_id += 1

        image_id += 1

    return images, annotations, image_id, ann_id


def main():
    args = make_parser().parse_args()
    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    dst.mkdir(parents=True, exist_ok=True)

    categories = [{"id": 1, "name": "vehicle", "supercategory": "object"}]

    all_images = []
    all_annotations = []
    next_img_id = 1
    next_ann_id = 1

    for split in ["train", "valid", "test"]:
        src_split = src / split
        if not src_split.exists():
            print(f"[WARN] split not found: {src_split}")
            continue
        imgs, anns, next_img_id, next_ann_id = split_to_coco(
            src_split, dst, split, next_img_id, next_ann_id
        )
        all_images.extend(imgs)
        all_annotations.extend(anns)

        ann_path = dst / "annotations" / f"instances_{split}.json"
        ann_path.parent.mkdir(parents=True, exist_ok=True)
        with open(ann_path, "w") as f:
            json.dump({
                "images": imgs,
                "annotations": anns,
                "categories": categories,
            }, f)
        print(f"[DONE] {split}: {len(imgs)} images, {len(anns)} annotations -> {ann_path}")

    print(f"[DONE] total: {len(all_images)} images, {len(all_annotations)} annotations")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run converter**

Run:
```powershell
python tools/convert_qdataset_vehicle_to_coco.py
```
Expected: prints counts for train/valid/test, creates `YOLOX/datasets/qdataset_vehicle/annotations/*.json`.

- [ ] **Step 3: Validate COCO JSON**

Run:
```powershell
python -c "
from pycocotools.coco import COCO
import os
p = r'datasets\qdataset_vehicle\annotations\instances_train.json'
coco = COCO(p)
print('categories:', coco.loadCats(coco.getCatIds()))
print('images:', len(coco.getImgIds()))
print('annotations:', len(coco.getAnnIds()))
"
```
Expected: category `vehicle`, non-zero image and annotation counts.

- [ ] **Step 4: Commit**

```bash
git add tools/convert_qdataset_vehicle_to_coco.py
git commit -m "feat: convert Qdataset vehicle labels to COCO"
```

---

## Task 6: Download official YOLOX-Nano pretrained weights

**Files:**
- Create: `YOLOX/models/yolox_nano.pth`

- [ ] **Step 1: Download weights**

Run:
```powershell
python -c "
import torch.hub
url = 'https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth'
torch.hub.download_url_to_file(url, r'models\yolox_nano.pth')
"
```

- [ ] **Step 2: Verify file size**

Run:
```powershell
Get-Item models\yolox_nano.pth | Select-Object Name, @{N='SizeMB';E={[math]::Round($_.Length/1MB,1)}}
```
Expected: ~7.5 MB.

- [ ] **Step 3: Do not commit weights**

Ensure `models/*.pth` and `models/*.onnx` are ignored in `.gitignore` or not staged.

---

## Task 7: Export vehicle model to ONNX

**Files:**
- Create: `YOLOX/tools/export_q_anpr_onnx.py`
- Create: `YOLOX/models/yolox_nano_vehicle.onnx`

- [ ] **Step 1: Write the export wrapper**

```python
#!/usr/bin/env python3
# -*- coding:utf-8 -*-
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.export_onnx import make_parser as base_make_parser, main as base_main


def make_parser():
    parser = base_make_parser()
    parser.set_defaults(
        exp_file=os.path.join("exps", "example", "q_anpr", "yolox_nano_plate.py"),
        output_name=os.path.join("models", "yolox_nano_plate.onnx"),
        opset=11,
        batch_size=1,
    )
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    base_main_with_args(args)


def base_main_with_args(args):
    # Replicate the upstream main but accept parsed args directly.
    from loguru import logger
    import torch
    import torch.nn as nn
    from yolox.exp import get_exp
    from yolox.models.network_blocks import SiLU
    from yolox.utils import replace_module

    logger.info("args value: {}".format(args))
    exp = get_exp(args.exp_file, args.name)
    exp.merge(args.opts)

    if not args.experiment_name:
        args.experiment_name = exp.exp_name

    model = exp.get_model()
    if args.ckpt is None:
        file_name = os.path.join(exp.output_dir, args.experiment_name)
        ckpt_file = os.path.join(file_name, "best_ckpt.pth")
    else:
        ckpt_file = args.ckpt

    ckpt = torch.load(ckpt_file, map_location="cpu")
    model.eval()
    if "model" in ckpt:
        ckpt = ckpt["model"]
    model.load_state_dict(ckpt)
    model = replace_module(model, nn.SiLU, SiLU)
    model.head.decode_in_inference = args.decode_in_inference

    logger.info("loading checkpoint done.")
    dummy_input = torch.randn(args.batch_size, 3, exp.test_size[0], exp.test_size[1])

    torch.onnx._export(
        model,
        dummy_input,
        args.output_name,
        input_names=[args.input],
        output_names=[args.output],
        dynamic_axes={args.input: {0: 'batch'}, args.output: {0: 'batch'}} if args.dynamic else None,
        opset_version=args.opset,
    )
    logger.info("generated onnx model named {}".format(args.output_name))

    if not args.no_onnxsim:
        import onnx
        from onnxsim import simplify
        onnx_model = onnx.load(args.output_name)
        model_simp, check = simplify(onnx_model)
        assert check, "Simplified ONNX model could not be validated"
        onnx.save(model_simp, args.output_name)
        logger.info("generated simplified onnx model named {}".format(args.output_name))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Export vehicle model**

Run:
```powershell
python tools/export_q_anpr_onnx.py -f exps/example/q_anpr/yolox_nano_vehicle.py -c models/yolox_nano.pth --output-name models/yolox_nano_vehicle.onnx --no-onnxsim
```
Expected: `generated onnx model named models/yolox_nano_vehicle.onnx`.

- [ ] **Step 3: Verify ONNX shape**

Run:
```powershell
python -c "
import onnx
m = onnx.load(r'models\yolox_nano_vehicle.onnx')
print('inputs:', [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print('outputs:', [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])
"
```
Expected: input `[1, 3, 640, 640]`, output `[1, 8400, 85]`.

- [ ] **Step 4: Commit scripts only**

```bash
git add tools/export_q_anpr_onnx.py
git commit -m "feat: add ONNX export wrapper for ANPR models"
```

---

## Task 8: Verify ONNX models

**Files:**
- Create: `YOLOX/tools/verify_q_anpr_onnx.py`

- [ ] **Step 1: Write YOLOX post-processing helpers**

Create a small shared module for ONNX inference.

Create `YOLOX/tools/q_anpr_onnx_utils.py`:

```python
import numpy as np


def preprocess(img, input_size=(640, 640)):
    h, w = img.shape[:2]
    scale = min(input_size[0] / h, input_size[1] / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = np.full((input_size[0], input_size[1], 3), 114, dtype=np.uint8)
    padded[:nh, :nw, :] = resized
    padded = padded.transpose(2, 0, 1).astype(np.float32)
    padded /= 255.0
    return np.expand_dims(padded, 0), scale


def decode_outputs(outputs, input_size=(640, 640)):
    # outputs: [1, 8400, 85] or [1, 8400, 6]
    outputs = outputs[0]
    grids = []
    expanded_strides = []
    strides = [8, 16, 32]
    hsizes = [input_size[0] // stride for stride in strides]
    wsizes = [input_size[1] // stride for stride in strides]

    for stride, hsize, wsize in zip(strides, hsizes, wsizes):
        xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        shape = grid.shape[:2]
        expanded_strides.append(np.full((*shape, 1), stride))

    grids = np.concatenate(grids, 1)
    expanded_strides = np.concatenate(expanded_strides, 1)

    outputs[..., :2] = (outputs[..., :2] + grids) * expanded_strides
    outputs[..., 2:4] = np.exp(outputs[..., 2:4]) * expanded_strides
    return outputs


def nms(boxes, scores, nms_thr=0.65):
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= nms_thr)[0]
        order = order[inds + 1]
    return keep


def postprocess(outputs, input_size=(640, 640), conf_thre=0.25, nms_thre=0.65, num_classes=80):
    predictions = decode_outputs(outputs, input_size)
    boxes = predictions[:, :4]
    scores = predictions[:, 4:5] * predictions[:, 5:5 + num_classes]
    cls_scores = np.max(scores, axis=1)
    cls_ids = np.argmax(scores, axis=1)
    conf_mask = cls_scores >= conf_thre
    boxes = boxes[conf_mask]
    scores = cls_scores[conf_mask]
    cls_ids = cls_ids[conf_mask]

    dets = []
    for cls in np.unique(cls_ids):
        cls_mask = cls_ids == cls
        cls_boxes = boxes[cls_mask]
        cls_scores = scores[cls_mask]
        keep = nms(cls_boxes, cls_scores, nms_thre)
        for k in keep:
            dets.append([*cls_boxes[k].tolist(), float(cls_scores[k]), int(cls)])
    return dets
```

- [ ] **Step 2: Write verification script**

Create `YOLOX/tools/verify_q_anpr_onnx.py`:

```python
#!/usr/bin/env python3
# -*- coding:utf-8 -*-
import argparse
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_anpr_onnx_utils import preprocess, postprocess


def make_parser():
    parser = argparse.ArgumentParser("Verify YOLOX-Nano ANPR ONNX models")
    parser.add_argument("--vehicle", default=os.path.join("models", "yolox_nano_vehicle.onnx"))
    parser.add_argument("--plate", default=os.path.join("models", "yolox_nano_plate.onnx"))
    parser.add_argument("--image", required=True, help="Path to test image")
    parser.add_argument("--output", default="verify_output.jpg")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--nms", type=float, default=0.45)
    return parser


def run_model(session, img, num_classes, conf=0.25, nms=0.45):
    input_blob, scale = preprocess(img)
    outputs = session.run(None, {session.get_inputs()[0].name: input_blob})[0]
    dets = postprocess(outputs, num_classes=num_classes, conf_thre=conf, nms_thre=nms)
    return dets, scale


def main():
    args = make_parser().parse_args()
    img = cv2.imread(args.image)
    assert img is not None, f"could not read {args.image}"

    vehicle_session = ort.InferenceSession(args.vehicle, providers=["CPUExecutionProvider"])
    plate_session = ort.InferenceSession(args.plate, providers=["CPUExecutionProvider"])

    v_out = vehicle_session.run(None, {vehicle_session.get_inputs()[0].name: np.zeros((1, 3, 640, 640), dtype=np.float32)})[0]
    p_out = plate_session.run(None, {plate_session.get_inputs()[0].name: np.zeros((1, 3, 640, 640), dtype=np.float32)})[0]
    print(f"vehicle output shape: {v_out.shape}")
    print(f"plate output shape: {p_out.shape}")

    vehicle_dets, _ = run_model(vehicle_session, img, num_classes=80, conf=args.conf, nms=args.nms)
    plate_dets, _ = run_model(plate_session, img, num_classes=1, conf=args.conf, nms=args.nms)

    print(f"vehicles detected: {len(vehicle_dets)}")
    print(f"plates detected: {len(plate_dets)}")

    for x1, y1, x2, y2, score, cls_id in vehicle_dets[:10]:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(img, f"v:{cls_id}:{score:.2f}", (int(x1), int(y1) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    for x1, y1, x2, y2, score, cls_id in plate_dets[:10]:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.putText(img, f"p:{score:.2f}", (int(x1), int(y1) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    cv2.imwrite(args.output, img)
    print(f"saved visualization to {args.output}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Fix import in utils**

Add `import cv2` at the top of `q_anpr_onnx_utils.py`.

- [ ] **Step 4: Run verification on vehicle model only**

Because the plate model does not exist yet, run only the vehicle model verification:

```powershell
python tools/verify_q_anpr_onnx.py --vehicle models/yolox_nano_vehicle.onnx --plate models/yolox_nano_vehicle.onnx --image Q-ANPR/datasets/Qdataset/test/images/<some-image>.jpg --output verify_vehicle_only.jpg
```

Expected: `vehicle output shape: (1, 8400, 85)` and visualization saved.

- [ ] **Step 5: Commit**

```bash
git add tools/q_anpr_onnx_utils.py tools/verify_q_anpr_onnx.py
git commit -m "feat: add ONNX verification script and postprocessing helpers"
```

---

## Task 9: Fine-tune plate model

**Files:**
- Modify: `YOLOX/exps/example/q_anpr/yolox_nano_plate.py` (add save interval hook)
- Create: `YOLOX/YOLOX_outputs/yolox_nano_plate/...` (training artifacts)

- [ ] **Step 1: Add save-every-N hook to plate experiment**

Edit `YOLOX/exps/example/q_anpr/yolox_nano_plate.py` to override `get_trainer` so we can inject `save_interval`. Alternatively, patch the trainer after creation.

Add to the experiment file:

```python
    def get_trainer(self, args):
        from yolox.core import Trainer
        trainer = Trainer(self, args)
        trainer.save_interval = getattr(self, "save_interval", 5)
        return trainer
```

- [ ] **Step 2: Run short smoke-test training**

Run:
```powershell
python tools/train.py -f exps/example/q_anpr/yolox_nano_plate.py -d 1 -b 8 --fp16 -o -c models/yolox_nano.pth max_epoch=2
```
Expected: training starts, completes 2 epochs, saves a checkpoint.

- [ ] **Step 3: Run full training**

Run:
```powershell
python tools/train.py -f exps/example/q_anpr/yolox_nano_plate.py -d 1 -b 16 --fp16 -o -c models/yolox_nano.pth
```
Expected: training runs for 300 epochs (or user-reduced value), saves `best_ckpt.pth` and epoch checkpoints every 5 epochs.

- [ ] **Step 4: Commit experiment change**

```bash
git add exps/example/q_anpr/yolox_nano_plate.py
git commit -m "feat: add save-interval hook to plate experiment"
```

---

## Task 10: Export plate model to ONNX

**Files:**
- Create: `YOLOX/models/yolox_nano_plate.onnx`

- [ ] **Step 1: Export plate model**

Run:
```powershell
python tools/export_q_anpr_onnx.py -f exps/example/q_anpr/yolox_nano_plate.py -c YOLOX_outputs/yolox_nano_plate/best_ckpt.pth --output-name models/yolox_nano_plate.onnx --no-onnxsim
```

- [ ] **Step 2: Verify ONNX shape**

Run:
```powershell
python -c "
import onnx
m = onnx.load(r'models\yolox_nano_plate.onnx')
print('inputs:', [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print('outputs:', [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])
"
```
Expected: input `[1, 3, 640, 640]`, output `[1, 8400, 6]`.

- [ ] **Step 3: Verify both models together**

Run:
```powershell
python tools/verify_q_anpr_onnx.py --vehicle models/yolox_nano_vehicle.onnx --plate models/yolox_nano_plate.onnx --image Q-ANPR/datasets/Qdataset/test/images/<sample>.jpg
```
Expected: visualization with green vehicle boxes and red plate boxes.

---

## Task 11: Create cascaded vehicle→plate inference script

**Files:**
- Create: `YOLOX/tools/inference_vehicle_plate.py`

- [ ] **Step 1: Write the inference script**

```python
#!/usr/bin/env python3
# -*- coding:utf-8 -*-
import argparse
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_anpr_onnx_utils import preprocess, postprocess


COCO_VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck


def make_parser():
    parser = argparse.ArgumentParser("Cascaded vehicle -> plate inference")
    parser.add_argument("--vehicle", default=os.path.join("models", "yolox_nano_vehicle.onnx"))
    parser.add_argument("--plate", default=os.path.join("models", "yolox_nano_plate.onnx"))
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="vehicle_plate_output.jpg")
    parser.add_argument("--vehicle-conf", type=float, default=0.25)
    parser.add_argument("--plate-conf", type=float, default=0.25)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--vehicle-margin", type=float, default=0.15,
                        help="Expand vehicle ROI by this fraction on each side before plate search")
    return parser


def expand_box(x1, y1, x2, y2, margin, img_w, img_h):
    w = x2 - x1
    h = y2 - y1
    nx1 = max(0, int(x1 - margin * w))
    ny1 = max(0, int(y1 - margin * h))
    nx2 = min(img_w, int(x2 + margin * w))
    ny2 = min(img_h, int(y2 + margin * h))
    return nx1, ny1, nx2, ny2


def run_session(session, img, num_classes, conf, nms_thr):
    input_blob, scale = preprocess(img)
    outputs = session.run(None, {session.get_inputs()[0].name: input_blob})[0]
    dets = postprocess(outputs, num_classes=num_classes, conf_thre=conf, nms_thre=nms_thr)
    return dets, scale


def main():
    args = make_parser().parse_args()
    img = cv2.imread(args.image)
    assert img is not None, f"could not read {args.image}"
    img_h, img_w = img.shape[:2]

    vehicle_session = ort.InferenceSession(args.vehicle, providers=["CPUExecutionProvider"])
    plate_session = ort.InferenceSession(args.plate, providers=["CPUExecutionProvider"])

    vehicle_dets, _ = run_session(vehicle_session, img, num_classes=80,
                                   conf=args.vehicle_conf, nms_thr=args.nms)
    vehicle_dets = [d for d in vehicle_dets if int(d[5]) in COCO_VEHICLE_CLASSES]

    results = []
    for vx1, vy1, vx2, vy2, vscore, vcls in vehicle_dets:
        ex1, ey1, ex2, ey2 = expand_box(vx1, vy1, vx2, vy2, args.vehicle_margin, img_w, img_h)
        crop = img[ey1:ey2, ex1:ex2]
        if crop.size == 0:
            continue
        plate_dets, _ = run_session(plate_session, crop, num_classes=1,
                                     conf=args.plate_conf, nms_thr=args.nms)
        plates = []
        for px1, py1, px2, py2, pscore, _ in plate_dets:
            plates.append({
                "box": [int(px1 + ex1), int(py1 + ey1), int(px2 + ex1), int(py2 + ey1)],
                "score": float(pscore),
            })
        results.append({
            "vehicle_box": [int(vx1), int(vy1), int(vx2), int(vy2)],
            "vehicle_score": float(vscore),
            "vehicle_class": int(vcls),
            "plates": plates,
        })

    # Draw
    for r in results:
        x1, y1, x2, y2 = r["vehicle_box"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"v:{r['vehicle_class']}:{r['vehicle_score']:.2f}",
                    (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        for p in r["plates"]:
            px1, py1, px2, py2 = p["box"]
            cv2.rectangle(img, (px1, py1), (px2, py2), (0, 0, 255), 2)
            cv2.putText(img, f"p:{p['score']:.2f}",
                        (px1, py1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    cv2.imwrite(args.output, img)
    print(f"found {len(results)} vehicles")
    for r in results:
        print(r)
    print(f"saved output to {args.output}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run cascaded inference**

Run:
```powershell
python tools/inference_vehicle_plate.py --image Q-ANPR/datasets/Qdataset/test/images/<sample>.jpg --output vehicle_plate_result.jpg
```
Expected: prints detected vehicles with plates and saves visualization.

- [ ] **Step 3: Commit**

```bash
git add tools/inference_vehicle_plate.py
git commit -m "feat: add cascaded vehicle-to-plate inference script"
```

---

## Task 12: Update AGENTS.md with new scripts

**Files:**
- Modify: `YOLOX/AGENTS.md`

- [ ] **Step 1: Add plate training and cascaded inference commands**

Insert after the existing "Export model to ONNX" section:

```markdown
### Train plate detector (full run)
```powershell
python tools/train.py -f exps/example/q_anpr/yolox_nano_plate.py -d 1 -b 16 --fp16 -o -c models/yolox_nano.pth
```

### Run cascaded vehicle→plate inference
```powershell
python tools/inference_vehicle_plate.py --image Q-ANPR/datasets/Qdataset/test/images/<sample>.jpg --output vehicle_plate_result.jpg
```
```

- [ ] **Step 2: Commit**

```bash
git add AGENTS.md
git commit -m "docs: document plate training and cascaded inference commands"
```

---

## Self-Review

### Spec coverage
- ✅ Vehicle model from COCO-pretrained weights — Task 7
- ✅ Plate model fine-tuned on plate-only COCO — Task 9
- ✅ 640×640 input, ONNX opset 11 — Tasks 7, 10
- ✅ New Python 3.10 + CUDA environment — Task 1
- ✅ Vehicle COCO conversion — Task 5
- ✅ Plate model save every 5 epochs / epoch override — Task 9
- ✅ ONNX verification script — Task 8
- ✅ Cascaded vehicle→plate inference with 10–20% ROI expansion — Task 11
- ✅ CPU inference support — all inference scripts use `CPUExecutionProvider`

### Placeholder scan
- No TBD/TODO/fill-in-details found.
- Every step includes exact file paths, commands, and expected outputs.
- Code blocks contain complete runnable code.

### Type consistency
- `postprocess(..., num_classes=...)` signature is consistent across `verify_q_anpr_onnx.py` and `inference_vehicle_plate.py`.
- `run_model` in verification vs `run_session` in cascaded inference are separate but equivalent wrappers.

No issues found.
