"""CPU target-level D0-U, D1-U and D1-M checks on actual predicted plate crops."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from yolox.utils import postprocess

from .pilot import REGIONS, iou, make_model, prepare


@torch.inference_mode()
def run(args: argparse.Namespace) -> None:
    """Evaluate frozen OCR variants, counting missing detector targets as failures."""
    sys.path.insert(0, str(args.ocr_root.resolve()))
    from regional_experiments.ctc import make_model as make_ocr
    from regional_experiments.evaluate import decode_ctc, scores
    from regional_experiments.layout import stitch_lines
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    ds = torch.load(args.detector, map_location='cpu', weights_only=True)
    detector = make_model(ds['classes']).eval()
    detector.load_state_dict(ds['model'])
    models, metadata = {}, {}
    for name, file in args.ocr_run:
        path = Path(file)
        state = torch.load(path, map_location='cpu', weights_only=True)
        model = make_ocr(state['alphabets'], state['mode'], state.get('architecture', 'resnet'), state['height'], state['width']).eval()
        model.load_state_dict(state['state_dict'])
        models[name] = (model, state)
        metadata[name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                          'architecture': state.get('architecture', 'resnet'), 'layout': state.get('layout', 'none')}
    rows = [r for r in json.loads(args.manifest.read_text())['rows'] if r['split'] == 'regression_test']
    targets_by_id = {r['id']: r for r in json.loads(args.ocr_manifest.read_text())['rows']}
    targets = [targets_by_id[r['id']] for r in rows]
    names = [name + '/' + policy for name in models for policy in ('oracle', 'detector', 'self')]
    outputs = {name: [] for name in names}
    private = []
    for row, target in zip(rows, targets):
        image = cv2.imread(str(args.datasets_root / row['image_path']))
        if image is None:
            raise ValueError('unreadable full frame')
        tensor, box = prepare(image, row['bbox_xyxy'], ds['size'])
        detections = postprocess(detector(torch.from_numpy(tensor[None]).float()), ds['classes'], .25, .45, class_agnostic=True)[0]
        values, matched, route = dict.fromkeys(names, ''), False, None
        if detections is not None:
            overlaps = iou(detections[:, :4], torch.from_numpy(box))
            best = int(overlaps.argmax())
            matched = bool(overlaps[best] >= .5)
            if matched:
                route = REGIONS[int(detections[best, 6])] if ds['classes'] == 3 else 'cis'
                ratio = min(ds['size'] / image.shape[0], ds['size'] / image.shape[1])
                xyxy = detections[best, :4].numpy() / ratio
                x1, y1 = np.maximum(0, np.floor(xyxy[:2])).astype(int)
                x2, y2 = np.minimum([image.shape[1], image.shape[0]], np.ceil(xyxy[2:])).astype(int)
                crop = image[y1:y2, x1:x2]
                if crop.size:
                    for name, (model, state) in models.items():
                        source = stitch_lines(crop) if state.get('layout') == 'stitch' else crop
                        x = cv2.cvtColor(cv2.resize(source, (state['width'], state['height'])), cv2.COLOR_BGR2RGB)
                        features, logits = model.features(torch.from_numpy(x.transpose(2, 0, 1)[None]).float() / 127.5 - 1)
                        routes = {'oracle': row['region'], 'detector': route, 'self': REGIONS[int(logits[0].argmax())]}
                        for policy, selected in routes.items():
                            key = 'all' if state['mode'] == 'unified' else selected
                            alphabet = state['alphabets'][key]
                            values[name + '/' + policy] = decode_ctc(model.recognize(features, selected).argmax(-1).tolist(), alphabet, len(alphabet))[0]
        for name in names:
            outputs[name].append(values[name])
        private.append({'id': row['id'], 'group_id': target['group_id'], 'region': row['region'],
                        'expected': target['text_canonical'], 'matched': matched, 'route': route, 'predictions': values})
    report = {'count': len(rows), 'classes': ds['classes'], 'device': 'cpu', 'models': metadata,
              'matched': sum(p['matched'] for p in private), 'scores': {n: scores(targets, v) for n, v in outputs.items()},
              'limitations': ['Historical detector-positive weak boxes; target IoU assignment.',
                              'CPU framework evaluation; not a production end-to-end/AP gate.']}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (args.output / 'predictions.json').write_text(json.dumps(private, ensure_ascii=False) + '\n')
    print(json.dumps(report), flush=True)


def main() -> None:
    """Run frozen detector/CTC integration checks without GPU training contention."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'ocr-manifest', 'datasets-root', 'ocr-root', 'detector', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--ocr-run', nargs=2, action='append', required=True, metavar=('NAME', 'CHECKPOINT'))
    run(parser.parse_args())


if __name__ == '__main__':
    main()
