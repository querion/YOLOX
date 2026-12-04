"""Train YOLOX regional classification while preserving localization weights."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import onnx
import torch
from torch import nn
from yolox.utils import postprocess

from .pilot import REGIONS, make_model, prepare, transfer

PREFIXES = ("head.cls_convs.", "head.cls_preds.")


def freeze_localization(model: nn.Module) -> None:
    """Allow gradients only in the regional classification towers and predictors."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(PREFIXES))


def training_mode(model: nn.Module) -> None:
    """Keep frozen BatchNorm buffers fixed while the head computes training losses."""
    model.train()
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm2d) and not name.startswith(PREFIXES):
            module.eval()


def frozen_hash(model: nn.Module) -> str:
    """Fingerprint every parameter/buffer outside the classification branch."""
    value = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if not name.startswith(PREFIXES):
            value.update(name.encode())
            value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def sample_order(
    rows: list[dict], generator: torch.Generator, sampling: str
) -> torch.Tensor:
    """Optionally balance four development strata, independently of test prevalence."""
    if sampling == "natural":
        return torch.randperm(len(rows), generator=generator)
    counts = Counter(row["stratum"] for row in rows)
    weights = torch.tensor(
        [1 / counts[row["stratum"]] for row in rows], dtype=torch.double
    )
    return torch.multinomial(weights, len(rows), replacement=True, generator=generator)


def match(boxes: torch.Tensor, targets: torch.Tensor) -> list[tuple[int, int]]:
    """Match every labelled box at IoU 0.5 without counting duplicate detections."""
    if not len(boxes) or not len(targets):
        return []
    intersection = (
        (
            torch.minimum(boxes[:, None, 2:], targets[None, :, 2:])
            - torch.maximum(boxes[:, None, :2], targets[None, :, :2])
        )
        .clamp(min=0)
        .prod(-1)
    )
    union = (
        (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(-1)[:, None]
        + (targets[:, 2:] - targets[:, :2]).clamp(min=0).prod(-1)[None, :]
        - intersection
    )
    overlaps = (intersection / union.clamp(min=1e-8)).cpu().numpy()
    adjacent = [
        sorted(np.flatnonzero(row >= 0.5).tolist(), key=lambda j: -row[j])
        for row in overlaps
    ]
    assigned = {}

    def augment(i, seen):
        for j in adjacent[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in assigned or augment(assigned[j], seen):
                assigned[j] = i
                return True
        return False

    for i in range(len(boxes)):
        augment(i, set())
    return sorted((i, j) for j, i in assigned.items())


def load(rows: list[dict], root: Path, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Preload letterboxed images and all targets into RAM, without disk crops."""
    count = max(len(r["targets"]) for r in rows)
    images = torch.empty((len(rows), 3, size, size), dtype=torch.uint8)
    labels = torch.zeros((len(rows), count, 5), dtype=torch.float32)

    def one(row):
        path = root / row["image_path"]
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != row["source_file_sha256"]:
            raise ValueError("source image changed since manifest audit")
        image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        tensor, _ = prepare(image, [0, 0, 1, 1], size)
        ratio = min(size / image.shape[0], size / image.shape[1])
        values = []
        for target in row["targets"]:
            box = np.asarray(target["bbox_xyxy"]) * ratio
            values.append(
                [
                    REGIONS.index(target["region"]),
                    *(box[:2] + box[2:]) / 2,
                    *(box[2:] - box[:2]),
                ]
            )
        return tensor, values

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (image, values) in enumerate(pool.map(one, rows)):
            images[i].copy_(torch.from_numpy(image))
            labels[i, : len(values)] = torch.tensor(values)
    return images, labels


@torch.inference_mode()
def evaluate(
    model: nn.Module, data: tuple, rows: list[dict], batch: int, classes: int
) -> dict:
    """Score geometric and correct-region recall separately on four strata."""
    model.eval()
    total, found, correct = Counter(), Counter(), Counter()
    images, labels = data
    for start in range(0, len(rows), batch):
        outputs = postprocess(
            model(images[start : start + batch].cuda().float()),
            classes,
            0.25,
            0.45,
            class_agnostic=True,
        )
        for j, output in enumerate(outputs):
            row = rows[start + j]
            stratum = row["stratum"]
            n = len(row["targets"])
            total[stratum] += n
            if output is None:
                continue
            label = labels[start + j, :n].cuda()
            boxes = torch.cat(
                (label[:, 1:3] - label[:, 3:5] / 2, label[:, 1:3] + label[:, 3:5] / 2),
                dim=1,
            )
            pairs = match(output[:, :4], boxes)
            found[stratum] += len(pairs)
            correct[stratum] += sum(
                int(output[a, 6]) == int(label[b, 0]) for a, b in pairs
            )
    strata = {
        s: {
            "count": n,
            "found": found[s],
            "correct": correct[s],
            "recall": found[s] / n,
            "joint_region_recall": correct[s] / n,
            "routing_among_found": correct[s] / found[s] if found[s] else 0.0,
        }
        for s, n in total.items()
    }
    return {
        "strata": strata,
        "macro_joint_region_recall": float(
            np.mean([v["joint_region_recall"] for v in strata.values()])
        ),
    }


def run(args: argparse.Namespace) -> None:
    """Select only on development; freeze the chosen checkpoint before any test."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if args.output.exists():
        raise FileExistsError(args.output)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads(args.manifest.read_text())
    if any(r["split"] not in ("train", "dev") for r in manifest["rows"]):
        raise ValueError("training manifest must not contain test records")
    rows = {
        s: [r for r in manifest["rows"] if r["split"] == s] for s in ("train", "dev")
    }
    if args.smoke:
        rows = {
            s: [
                r
                for k in ("ru", "cis", "cn", "mn")
                for r in [v for v in values if v["stratum"] == k][:2]
            ]
            for s, values in rows.items()
        }
    required = sum(len(v) for v in rows.values()) * 3 * args.size**2
    if required > args.max_preload_mib * 1024**2:
        raise ValueError("preload exceeds memory limit")
    data = {
        s: load(values, args.datasets_root, args.size) for s, values in rows.items()
    }
    print("RAM preload complete", {s: len(v) for s, v in rows.items()}, flush=True)
    model = make_model(3)
    transfer(model, args.checkpoint)
    if args.scope == "classification":
        freeze_localization(model)
    model.cuda()
    before = frozen_hash(model)
    baseline = make_model(1)
    transfer(baseline, args.checkpoint)
    baseline.cuda()
    reference = evaluate(baseline, data["dev"], rows["dev"], args.batch_size, 1)
    del baseline
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.0001,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=args.lr * 0.05
    )
    args.output.mkdir(parents=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        {
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "source_sha256": {
                name: hashlib.sha256(
                    (Path(__file__).parent / name).read_bytes()
                ).hexdigest()
                for name in ("pilot.py", "russia_manifest.py", "train_region_branch.py")
            },
            "initial_checkpoint_sha256": hashlib.sha256(
                args.checkpoint.read_bytes()
            ).hexdigest(),
            "frozen_sha256": before,
            "trainable_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            "reference_dev": reference,
            "test_opened": False,
        }
    )
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    best = -1.0
    last = 0
    history = []
    generator = torch.Generator().manual_seed(args.seed)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        if args.scope == "classification":
            training_mode(model)
        else:
            model.train()
        total_loss = 0.0
        epoch_started = time.perf_counter()
        for indices in sample_order(rows["train"], generator, args.sampling).split(
            args.batch_size
        ):
            images = data["train"][0][indices].cuda().float()
            labels = data["train"][1][indices].cuda()
            loss = model(images, labels)["total_loss"]
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite detector loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 10.0
            )
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        schedule.step()
        metric = evaluate(model, data["dev"], rows["dev"], args.batch_size, 3)
        eligible = all(
            v["recall"]
            >= reference["strata"][s]["recall"] - args.max_recall_drop - 1e-12
            for s, v in metric["strata"].items()
        )
        if eligible and metric["macro_joint_region_recall"] > best:
            best = metric["macro_joint_region_recall"]
            last = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "classes": 3,
                    "size": args.size,
                    "epoch": epoch,
                },
                args.output / "best.pt",
            )
        item = {
            "epoch": epoch,
            "loss": total_loss / len(rows["train"]),
            "dev": metric,
            "eligible_geometry": eligible,
            "epoch_seconds": time.perf_counter() - epoch_started,
        }
        history.append(item)
        (args.output / "progress.json").write_text(
            json.dumps({"best_epoch": last, "history": history}, indent=2) + "\n"
        )
        print(json.dumps(item), flush=True)
        if last and epoch - last >= args.patience:
            break
    unchanged = frozen_hash(model) == before
    if args.scope == "classification" and not unchanged:
        raise RuntimeError("frozen localization parameters/buffers changed")
    result = {
        "epochs": epoch,
        "best_epoch": last,
        "elapsed_seconds": time.perf_counter() - started,
        "frozen_localization_unchanged": unchanged,
        "test_opened": False,
    }
    if last:
        model.load_state_dict(
            torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)[
                "model"
            ]
        )
        model.cpu().eval()
        torch.onnx.export(
            model,
            torch.zeros(1, 3, args.size, args.size),
            str(args.output / "detector.onnx"),
            input_names=["images"],
            output_names=["detections"],
            opset_version=17,
            dynamo=False,
            dynamic_axes={"images": {0: "batch"}, "detections": {0: "batch"}},
        )
        onnx.checker.check_model(onnx.load(str(args.output / "detector.onnx")))
    (args.output / "complete.json").write_text(json.dumps(result) + "\n")
    print(json.dumps(result), flush=True)
    if not last:
        raise RuntimeError(
            "no checkpoint passed the predeclared development geometry gate"
        )


def main() -> None:
    """Run the frozen-localization repair in the dedicated WSL environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "datasets-root", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--max-recall-drop", type=float, default=0.01)
    parser.add_argument("--max-preload-mib", type=int, default=15000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--scope", choices=["classification", "all"], default="classification"
    )
    parser.add_argument("--sampling", choices=["natural", "strata"], default="natural")
    args = parser.parse_args()
    if (
        min(
            args.epochs,
            args.patience,
            args.batch_size,
            args.size,
            args.lr,
            args.max_preload_mib,
        )
        <= 0
        or args.size % 32
        or not 0 <= args.max_recall_drop <= 1
    ):
        parser.error("invalid training limits")
    run(args)


if __name__ == "__main__":
    main()
