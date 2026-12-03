"""Matched one/three-class YOLOX-Nano pilot on recovered source annotations."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead
from yolox.utils import postprocess

REGIONS = ('cis', 'cn', 'mn')


def make_model(classes: int) -> YOLOX:
    """Construct the existing Nano architecture with explicit class count."""
    model = YOLOX(YOLOPAFPN(.33, .25, depthwise=True), YOLOXHead(classes, .25, depthwise=True))
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eps, module.momentum = .001, .03
    model.head.initialize_biases(.01)
    return model


def transfer(model: YOLOX, checkpoint: Path) -> None:
    """Transfer all plate weights and replicate the one-class logits for regions."""
    # Existing YOLOX checkpoints include NumPy scalar evaluation metadata.
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype,
                                           type(np.dtype(np.float64)), type(np.dtype(np.float32))]):
        source = torch.load(checkpoint, map_location='cpu', weights_only=True)['model']
    target = model.state_dict()
    for key, value in target.items():
        original = source[key]
        if original.shape == value.shape:
            target[key] = original
        elif 'cls_preds' in key and original.shape[0] == 1:
            target[key] = original.repeat((value.shape[0],) + (1,) * (value.ndim - 1))
        else:
            raise ValueError(f'incompatible checkpoint tensor: {key}')
    model.load_state_dict(target)


def prepare(image: np.ndarray, bbox: list, size: int) -> tuple[np.ndarray, np.ndarray]:
    """YOLOX BGR letterbox, raw 0..255 pixels, and scaled xyxy target."""
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    resized = cv2.resize(image, (int(width * ratio), int(height * ratio)))
    canvas[:resized.shape[0], :resized.shape[1]] = resized
    return canvas.transpose(2, 0, 1), np.array(bbox, dtype=np.float32) * ratio


def load_images(rows: list[dict], root: Path, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep image tensors in RAM only; do not materialize a derived image dataset."""
    def one(row):
        image = cv2.imread(str(root / row['image_path']))
        if image is None:
            raise ValueError('cannot decode source full frame')
        return prepare(image, row['bbox_xyxy'], size)
    images = torch.empty((len(rows), 3, size, size), dtype=torch.uint8)
    boxes = torch.empty((len(rows), 4), dtype=torch.float32)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (image, box) in enumerate(pool.map(one, rows)):
            images[i].copy_(torch.from_numpy(image))
            boxes[i].copy_(torch.from_numpy(box))
    return images, boxes


def iou(boxes: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute pairwise IoU against a single target box."""
    intersection = (torch.minimum(boxes[:, 2:], target[2:]) - torch.maximum(boxes[:, :2], target[:2])).clamp(min=0).prod(1)
    areas = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(1)
    area = (target[2:] - target[:2]).clamp(min=0).prod()
    return intersection / (areas + area - intersection).clamp(min=1e-6)


@torch.inference_mode()
def evaluate(model, images, boxes, rows, batch, classes) -> dict:
    """Measure matched-box/region recall on weak labels, not unbiased detection AP."""
    model.eval()
    totals, geometric, classified = Counter(), Counter(), Counter()
    unmatched_predictions = 0
    for start in range(0, len(rows), batch):
        outputs = postprocess(model(images[start:start + batch].cuda().float()), classes, .25, .45, class_agnostic=True)
        for j, output in enumerate(outputs):
            row = rows[start + j]
            region = row['region']
            totals[region] += 1
            if output is None:
                continue
            overlaps = iou(output[:, :4], boxes[start + j].cuda())
            best = int(overlaps.argmax())
            matched = bool(overlaps[best] >= .5)
            geometric[region] += matched
            classified[region] += matched and (classes == 1 or int(output[best, 6]) == REGIONS.index(region))
            unmatched_predictions += len(output) - int(matched)
    metrics = {r: {'count': n, 'geometric_recall': geometric[r] / n,
                   'class_correct_recall': classified[r] / n} for r, n in totals.items()}
    return {'regions': metrics, 'macro_geometric_recall': float(np.mean([m['geometric_recall'] for m in metrics.values()])),
            'macro_class_recall': float(np.mean([m['class_correct_recall'] for m in metrics.values()])),
            'unmatched_predictions_not_certified_fp': unmatched_predictions}


def train(args: argparse.Namespace) -> None:
    """Fine-tune a bounded paired detector pilot and select on development only."""
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    rows = {s: [r for r in manifest['rows'] if r['split'] == s] for s in ('train', 'dev')}
    if args.smoke:
        rows = {s: [r for region in REGIONS for r in [x for x in rs if x['region'] == region][:4]] for s, rs in rows.items()}
    data = {s: load_images(rs, args.datasets_root, args.size) for s, rs in rows.items()}
    print('RAM preload complete', {s: len(rs) for s, rs in rows.items()}, flush=True)
    model = make_model(args.classes)
    transfer(model, args.checkpoint)
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * .05)
    generator = torch.Generator().manual_seed(args.seed)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                   'initial_checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                   'torch': torch.__version__, 'image_cache': 'RAM only', 'test_opened': False})
    (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    best, last_improved, history = -1., 0, []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, epoch_start = 0., time.perf_counter()
        order = torch.randperm(len(rows['train']), generator=generator)
        for indexes in order.split(args.batch_size):
            images, boxes = data['train'][0][indexes].cuda().float(), data['train'][1][indexes]
            labels = torch.zeros(len(indexes), 1, 5, device='cuda')
            labels[:, 0, 1:3] = ((boxes[:, :2] + boxes[:, 2:]) / 2).cuda()
            labels[:, 0, 3:5] = (boxes[:, 2:] - boxes[:, :2]).cuda()
            if args.classes == 3:
                labels[:, 0, 0] = torch.tensor([REGIONS.index(rows['train'][i]['region']) for i in indexes.tolist()], device='cuda')
            loss = model(images, labels)['total_loss']
            if not torch.isfinite(loss):
                raise RuntimeError('non-finite detector loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indexes)
        scheduler.step()
        metric = evaluate(model, *data['dev'], rows['dev'], args.batch_size, args.classes)
        score = metric['macro_class_recall']
        if score > best:
            best, last_improved = score, epoch
            torch.save({'model': model.state_dict(), 'classes': args.classes, 'size': args.size, 'epoch': epoch}, args.output / 'best.pt')
        item = {'epoch': epoch, 'loss': total_loss / len(rows['train']), 'dev': metric,
                'epoch_seconds': time.perf_counter() - epoch_start}
        history.append(item)
        (args.output / 'progress.json').write_text(json.dumps({'best_epoch': last_improved, 'history': history}, indent=2) + '\n')
        print(json.dumps(item), flush=True)
        if epoch - last_improved >= args.patience:
            break
    (args.output / 'complete.json').write_text(json.dumps({'epochs': epoch, 'best_epoch': last_improved,
         'elapsed_seconds': time.perf_counter() - started, 'test_opened': False}) + '\n')


def main() -> None:
    """Run the matched detector CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--datasets-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--classes', type=int, choices=[1, 3], required=True)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--size', type=int, default=640)
    parser.add_argument('--lr', type=float, default=.0001)
    parser.add_argument('--seed', type=int, default=20261203)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.size < 32 or args.size % 32:
        parser.error('positive limits and size divisible by 32 required')
    train(args)


if __name__ == '__main__':
    main()
