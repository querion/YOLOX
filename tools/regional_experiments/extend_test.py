"""Extend a frozen regional test with annotation-only, split-isolated records."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2

from .recover import locate_crop, source_key

REGIONS = ('cis', 'cn', 'mn')


def sha(path: Path) -> str:
    """Fingerprint a source without modifying it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligible_rows(base: list[dict], corpus: list[dict]) -> list[dict]:
    """Exclude training/development identities and preserve the original test."""
    used = {r['id'] for r in base}
    protected = {r['group_id'] for r in corpus if r['split'] in ('train', 'dev')}
    if any(r['group_id'] in protected for r in base if r['split'] == 'regression_test'):
        raise ValueError('base test overlaps OCR train/dev groups')
    return sorted((r for r in corpus if r['split'] == 'regression_test'
                   and r['id'] not in used and r['group_id'] not in protected),
                  key=lambda r: r['id'])


def accept(row: dict, counts: Counter, quotas: dict, blocked: set,
           seen: set, groups: set) -> str:
    """Reject full-frame leakage and repeated test identities before admission."""
    if counts[row['region']] >= quotas[row['region']]:
        return 'quota_full'
    if row['source_file_sha256'] in blocked:
        return 'train_dev_full_frame'
    if row['source_file_sha256'] in seen or row['group_id'] in groups:
        return 'duplicate_test_identity'
    counts[row['region']] += 1
    seen.add(row['source_file_sha256'])
    groups.add(row['group_id'])
    return 'accepted'


def run(args: argparse.Namespace) -> None:
    """Recover additional boxes deterministically without changing frozen splits."""
    if args.output.exists():
        raise FileExistsError(args.output)
    cv2.setNumThreads(1)
    base = json.loads(args.base_manifest.read_text())['rows']
    corpus = json.loads(args.ocr_manifest.read_text())['rows']
    quotas = dict(zip(REGIONS, args.counts))
    original = [r for r in base if r['split'] == 'regression_test']
    counts = Counter(r['region'] for r in original)
    if any(quotas[r] < counts[r] for r in REGIONS):
        raise ValueError('quotas must retain every original test record')
    seen = {r['source_file_sha256'] for r in original}
    groups = {r['group_id'] for r in original}
    blocked = {r['source_file_sha256'] for r in base if r['split'] != 'regression_test'}
    if seen & blocked or len(seen) != len(original) or len(groups) != len(original):
        raise ValueError('base test is not isolated and unique')
    index = defaultdict(list)
    log = json.loads(args.crop_log.read_text())
    for country, entries in log.items():
        for filename, record in entries.items():
            output = Path(record.get('output', '').replace('\\', '/'))
            if (record.get('status') == 'success' and not record.get('perspective_applied')
                    and output.parts[:2] == ('downloaded_images', country)
                    and Path(filename).name == filename):
                index[source_key(country, output.stem)].append(filename)
    root = args.datasets_root.resolve()

    def recover(row: dict) -> dict | None:
        crop_path = (root / row['image_path']).resolve()
        if not crop_path.is_relative_to(root):
            raise ValueError('crop outside dataset root')
        crop = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)
        country = row['country'].lower()
        matches = []
        for filename in index[source_key(country, row['text_raw'])]:
            relative = Path('PlatesMania/downloaded_images') / country / filename
            path = (root / relative).resolve()
            if not path.is_relative_to(root):
                raise ValueError('full frame outside dataset root')
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            box = locate_crop(image, crop)
            if box:
                matches.append((box['correlation'], relative.as_posix(), box, image.shape, sha(path)))
        if not matches:
            return None
        _, relative, box, shape, fingerprint = max(matches, key=lambda x: (x[0], x[1]))
        return {**row, 'crop_image_path': row['image_path'], 'image_path': relative,
                'width': shape[1], 'height': shape[0], **box,
                'box_status': 'recovered_historical_detector_crop_unreviewed',
                'region_source': 'country_directory', 'source_file_sha256': fingerprint}

    candidates = eligible_rows(base, corpus)
    additions, reasons = [], Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for region in REGIONS:
            rows = [r for r in candidates if r['region'] == region and
                    source_key(r['country'].lower(), r['text_raw']) in index]
            for start in range(0, len(rows), 64):
                if counts[region] >= quotas[region]:
                    break
                for row in pool.map(recover, rows[start:start + 64]):
                    reason = 'no_unique_match' if row is None else accept(row, counts, quotas, blocked, seen, groups)
                    reasons[reason] += 1
                    if reason == 'accepted':
                        additions.append(row)
                print(json.dumps({'counts': counts, 'reasons': reasons}), flush=True)
    if dict(counts) != quotas:
        raise ValueError(f'insufficient isolated test records: {dict(counts)}; requested {quotas}')
    output = {'schema': 'regional-box-manifest.v1', 'rows': base + additions}
    report = {'base_manifest_sha256': sha(args.base_manifest), 'ocr_manifest_sha256': sha(args.ocr_manifest),
              'crop_log_sha256': sha(args.crop_log), 'counts': counts, 'original_test': len(original),
              'added_test': len(additions), 'selection': 'existing test retained, ascending opaque id by region',
              'reasons': reasons, 'train_dev_unchanged': True, 'test_unique_full_frames': len(seen),
              'test_unique_groups': len(groups), 'images_copied': 0,
              'limitations': ['Historical detector-positive weak boxes, not independent human GT.',
                              'Existing specialist training provenance is not independently isolated.',
                              'No retraining or threshold selection; unchanged v2 labels.']}
    args.output.mkdir(parents=True)
    (args.output / 'manifest.json').write_text(json.dumps(output, ensure_ascii=False) + '\n', encoding='utf-8')
    report['manifest_sha256'] = sha(args.output / 'manifest.json')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def main() -> None:
    """Build a larger test while keeping the original training and dev immutable."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base-manifest', 'ocr-manifest', 'crop-log', 'datasets-root', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--counts', type=int, nargs=3, default=[900, 300, 150], metavar=('CIS', 'CN', 'MN'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if min(*args.counts, args.workers) < 1:
        parser.error('positive counts/workers required')
    run(args)


if __name__ == '__main__':
    main()
