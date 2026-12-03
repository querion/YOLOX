"""Frozen detector and actual-crop OCR evaluation on weak full-frame annotations."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import onnx
import torch
from yolox.utils import postprocess

from .pilot import REGIONS, iou, make_model, prepare


@torch.inference_mode()
def run(args: argparse.Namespace) -> None:
    """Count missed targets as OCR failures and preserve paired target records."""
    sys.path.insert(0, str(args.ocr_root.resolve()))
    from regional_experiments.evaluate import FixedSlot, Session, probabilities, scores
    from regional_experiments.manifest import canonical
    import onnxruntime as ort
    if args.device == 'cuda':
        ort.preload_dlls()
    provider = 'CUDAExecutionProvider' if args.device == 'cuda' else 'CPUExecutionProvider'
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    model = make_model(checkpoint['classes'])
    model.load_state_dict(checkpoint['model'])
    model.eval().to(args.device)
    size, classes = checkpoint['size'], checkpoint['classes']
    q, o = args.qanpr_root, args.ocr_root
    paths = {
        'cis': (q / 'models/ocr/2026-09-26_22-15-13_cis-russia-latin.onnx',
                q / 'models/ocr/2026-09-26_22-15-13_cis-russia-latin.yaml'),
        'cn': (q / 'models/ocr/2026-07-30_20-04-05_china.onnx',
               o / 'platesmania_china_finetuning/outputs/2026-07-30_20-04-05/plate_config.yaml'),
        'mn': (q / 'models/ocr/2026-07-30_19-25-50_mongolia.onnx',
               o / 'platesmania_finetuning/outputs/mongolia/2026-07-30_19-25-50/plate_config.yaml')}
    recognizers = {r: FixedSlot(*p, provider) for r, p in paths.items()}
    classifier = Session(q / 'models/classifier/efficientnet-b0-country.onnx', provider)
    rows = [r for r in json.loads(args.manifest.read_text())['rows'] if r['split'] == args.split]
    # Text lives in the OCR manifest, joined by opaque id; never infer it from pixels.
    ocr_rows = {r['id']: r for r in json.loads(args.ocr_manifest.read_text())['rows']}
    targets = [ocr_rows[r['id']] for r in rows]
    outputs = {k: [] for k in ('oracle_ocr', 'classifier_ocr', 'detector_ocr')}
    totals, found, correct, confusion = Counter(), Counter(), Counter(), Counter()
    private, unmatched = [], 0
    mean = np.array([.485, .456, .406], np.float32)
    std = np.array([.229, .224, .225], np.float32)
    for row, target in zip(rows, targets):
        image = cv2.imread(str(q / 'datasets' / row['image_path']))
        if image is None:
            raise ValueError('unreadable full frame')
        tensor, box = prepare(image, row['bbox_xyxy'], size)
        detection = postprocess(model(torch.from_numpy(tensor[None]).to(args.device).float()), classes,
                                .25, .45, class_agnostic=True)[0]
        region = row['region']
        totals[region] += 1
        values = {k: '' for k in outputs}
        matched, detector_route, classifier_route = False, None, None
        detector_confidence = None
        if detection is not None:
            overlaps = iou(detection[:, :4], torch.tensor(box, device=args.device))
            best = int(overlaps.argmax())
            matched = bool(overlaps[best] >= .5)
            unmatched += len(detection) - int(matched)
            if matched:
                found[region] += 1
                detector_route = REGIONS[int(detection[best, 6])] if classes == 3 else 'cis'
                detector_confidence = float(detection[best, 5])
                correct[region] += detector_route == region
                confusion[region, detector_route] += 1
                ratio = min(size / image.shape[0], size / image.shape[1])
                xyxy = detection[best, :4].cpu().numpy() / ratio
                x1, y1 = np.maximum(0, np.floor(xyxy[:2])).astype(int)
                x2, y2 = np.minimum([image.shape[1], image.shape[0]], np.ceil(xyxy[2:])).astype(int)
                crop = image[y1:y2, x1:x2]
                if crop.size:
                    texts = {r: m.predict(crop) for r, m in recognizers.items()}
                    x = cv2.cvtColor(cv2.resize(crop, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
                    logits = classifier.run(((x - mean) / std).transpose(2, 0, 1)[None])[0]
                    index = int(probabilities(logits).argmax())
                    classifier_route = 'cn' if index == 3 else 'mn' if index == 8 else 'cis'
                    values = {'oracle_ocr': texts[region], 'classifier_ocr': texts[classifier_route],
                              'detector_ocr': texts[detector_route]}
        for key in outputs:
            outputs[key].append(values[key])
        private.append({'id': row['id'], 'group_id': target['group_id'], 'region': region,
                        'expected': target['text_canonical'], 'matched': matched,
                        'detector_route': detector_route, 'classifier_route': classifier_route,
                        'detector_confidence': detector_confidence,
                        'predictions': values,
                        'correct': {k: canonical(v) == target['text_canonical'] for k, v in values.items()}})
    metrics = {r: {'count': n, 'geometric_recall': found[r] / n,
                   'class_correct_recall': correct[r] / n} for r, n in totals.items()}
    report = {'split': args.split, 'classes': classes, 'count': len(rows), 'epoch': checkpoint['epoch'],
              'device': args.device, 'ocr_provider': provider,
              'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              'regions': metrics, 'scores': {k: scores(targets, v) for k, v in outputs.items()},
              'routing_confusion': [{'actual': a, 'predicted': p, 'count': n} for (a, p), n in sorted(confusion.items())],
              'unmatched_predictions_not_certified_fp': unmatched,
              'limitations': ['Historical detector-positive selection; weak target boxes.',
                              'IoU target assignment, other plates unlabelled; not unbiased AP/E2E.',
                              'Historical OCR regression provenance is not independent.']}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (args.output / 'predictions.json').write_text(json.dumps(private, ensure_ascii=False) + '\n')
    model.cpu()
    torch.onnx.export(model, torch.zeros(1, 3, size, size), str(args.output / 'detector.onnx'),
                      input_names=['images'], output_names=['detections'],
                      dynamic_axes={'images': {0: 'batch'}, 'detections': {0: 'batch'}},
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(onnx.load(str(args.output / 'detector.onnx')))
    print(json.dumps(report), flush=True)


def main() -> None:
    """Run frozen detector target diagnostics without saving cropped photos."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'ocr-manifest', 'qanpr-root', 'ocr-root', 'checkpoint', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--split', choices=['dev', 'regression_test'], default='regression_test')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
