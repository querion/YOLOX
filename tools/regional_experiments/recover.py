"""Recover historical crop boxes by image matching, without copying photos.

Recovered detector-derived boxes are weak annotations, not manually reviewed GT.
Country is inherited from the verified source directory, never inferred by OCR.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def canonical(text: str) -> str:
    """Use the experiment's explicit visual-equivalent label map."""
    return text.upper().translate(str.maketrans('АВЕКМНОРСТУХ', 'ABEKMHOPCTYX'))


def source_key(country: str, text: str) -> tuple[str, str]:
    """Apply documented Mongolia filename corrections only for source linkage."""
    if country == 'mongolia':
        text = text.replace('_', '').replace('Y', 'Ү')
    return country, canonical(text)


def locate_crop(image: np.ndarray, crop: np.ndarray, threshold: float = .98) -> dict | None:
    """Locate a same-scale JPEG crop with a high unique correlation peak."""
    if image is None or crop is None or min(crop.shape[:2]) < 8:
        return None
    ih, iw = image.shape[:2]
    h, w = crop.shape[:2]
    if h > ih or w > iw or float(crop.std()) < 10:
        return None
    values = cv2.matchTemplate(image, crop, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(values)
    if not np.isfinite(score) or score < threshold:
        return None
    # Reject another distinct location, while allowing neighboring peak pixels.
    values[max(0, y - h // 2):y + h // 2 + 1, max(0, x - w // 2):x + w // 2 + 1] = -1
    second = float(values.max())
    if score - second < .02:
        return None
    return {'bbox_xyxy': [x, y, x + w, y + h], 'correlation': score, 'second_peak': second}


def recover(args: argparse.Namespace) -> dict:
    """Write only private annotations and an aggregate recovery report."""
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    source = json.loads(args.ocr_manifest.read_text(encoding='utf-8'))
    log = json.loads(args.crop_log.read_text(encoding='utf-8'))
    index: dict = defaultdict(list)
    for country, entries in log.items():
        for filename, record in entries.items():
            if record.get('status') != 'success' or record.get('perspective_applied'):
                continue
            output = Path(record['output'].replace('\\', '/'))
            if output.parts[:2] != ('downloaded_images', country):
                continue
            index[source_key(country, output.stem)].append(filename)
    counts = Counter()
    selected = []
    for row in sorted(source['rows'], key=lambda x: x['id']):
        if row['split'] not in ('train', 'dev', 'regression_test'):
            continue
        key = (row['split'], row['region'])
        cap = args.train_per_region if row['split'] == 'train' else args.eval_per_region
        if counts[key] >= cap:
            continue
        if source_key(row['country'].lower(), row['text_raw']) not in index:
            continue
        selected.append(row)
        counts[key] += 1

    def one(row: dict) -> tuple[dict | None, str]:
        country = row['country'].lower()
        crop = cv2.imread(str(args.datasets_root / row['image_path']), cv2.IMREAD_GRAYSCALE)
        if crop is None:
            return None, 'missing_crop'
        matches = []
        for filename in index[source_key(country, row['text_raw'])]:
            relative = Path('PlatesMania/downloaded_images') / country / filename
            path = args.datasets_root / relative
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            box = locate_crop(image, crop)
            if box:
                matches.append((box['correlation'], relative, box, image.shape))
        if not matches:
            return None, 'no_unique_match'
        matches.sort(key=lambda x: -x[0])
        _, relative, box, shape = matches[0]
        return {**row, 'crop_image_path': row['image_path'], 'image_path': relative.as_posix(),
                'width': shape[1], 'height': shape[0], **box,
                'box_status': 'recovered_historical_detector_crop_unreviewed',
                'region_source': 'country_directory',
                'source_file_sha256': hashlib.sha256((args.datasets_root / relative).read_bytes()).hexdigest()}, 'matched'

    accepted, reasons = [], Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (row, reason) in enumerate(pool.map(one, selected)):
            reasons[reason] += 1
            if row:
                accepted.append(row)
            if (i + 1) % 100 == 0:
                print(f'recovered {len(accepted)} from {i + 1}/{len(selected)} candidates', flush=True)
    # A full image must never cross split boundaries, even when it has several crops.
    source_splits = defaultdict(set)
    for row in accepted:
        source_splits[row['source_file_sha256']].add(row['split'])
    quarantined = {key for key, splits in source_splits.items() if len(splits) > 1}
    accepted = [r for r in accepted if r['source_file_sha256'] not in quarantined]
    report = {'schema': 'regional-box-recovery.v1', 'candidate_count': len(selected),
              'matched': len(accepted), 'reasons': dict(reasons),
              'cross_split_images_quarantined': len(quarantined),
              'counts': {split: dict(Counter(r['region'] for r in accepted if r['split'] == split)) for split in ('train', 'dev', 'regression_test')},
              'images_copied': 0, 'manually_reviewed': False,
              'limitations': ['Historical detector-positive selection bias.',
                              'Only one target plate annotated; other plates may be unlabelled.',
                              'Recovered boxes are not independent human ground truth.']}
    (args.output / 'manifest.json').write_text(json.dumps({'schema': 'regional-box-manifest.v1', 'rows': accepted}, ensure_ascii=False) + '\n', encoding='utf-8')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    return report


def main() -> None:
    """Run the bounded crop-to-source matching CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ocr-manifest', type=Path, required=True)
    parser.add_argument('--crop-log', type=Path, required=True)
    parser.add_argument('--datasets-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-per-region', type=int, default=1000)
    parser.add_argument('--eval-per-region', type=int, default=150)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if min(args.train_per_region, args.eval_per_region, args.workers) < 1:
        parser.error('limits must be positive')
    recover(args)


if __name__ == '__main__':
    main()
