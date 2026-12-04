# Regional plate experiment (WSL, annotation-only)

This isolated pilot tests one-class versus three-class (`cis`, `cn`, `mn`)
YOLOX on the same images. No production model is changed. Use a new Linux Python
environment as requested for this experiment, not the existing Windows env.

## Recover existing crop provenance

Country is inherited from the PlatesMania source directory. The old crop log
retains source/crop relationships but not coordinates. Recover coordinates by
matching the actual JPEG crop to the full photograph at the original scale.
Reject correlation below 0.98, non-unique peaks and crops without sufficient
texture. Mongolia source linkage applies the documented underscore and Y/Ү
filename corrections before canonical label comparison. Images are never copied.

```bash
python -m pytest tests/test_regional_recovery.py -q -p no:cacheprovider
python -u -m tools.regional_experiments.recover \
  --ocr-manifest "$OCR_MANIFEST" --crop-log "$CROP_LOG" \
  --datasets-root "$DATASETS_ROOT" --output "$OUTPUT_DIR" \
  --train-per-region 1000 --eval-per-region 150
```

The 2026-12-03 WSL run recovered 3,899 of 3,900 selected records:
2,999 training (999 CIS, 1,000 CN, 1,000 MN), 450 development and 450 historical
regression records (150 per region each). One candidate had no unique match.
No source-image hash crossed splits; original OCR grouping is retained.

These are **historical detector-derived boxes**, not independently reviewed
ground truth. The selection includes only historically detected, successfully
cropped plates; additional plates in a frame may be unlabelled. A paired pilot
can test region separability and runtime effects on this slice, but cannot prove
production recall, false-positive rate or unbiased end-to-end accuracy. Independent
manual full-frame annotation and negatives remain necessary for promotion.

## Matched detector pilot

```bash
python -m pytest tests/test_regional_recovery.py tests/test_regional_pilot.py -q -p no:cacheprovider
python -u -m tools.regional_experiments.pilot \
  --manifest "$BOX_MANIFEST" --datasets-root "$DATASETS_ROOT" \
  --checkpoint "$PLATE_CHECKPOINT" --output "$OUTPUT_DIR" --classes 1
```

Repeat with `--classes 3` and a new output directory. Both arms use the existing
plate Nano checkpoint, 640x640 BGR raw pixels, the same sample order, AdamW,
15 epochs and patience 5. The three-class head replicates the original class
weights at initialization; all other tensors are identical. Development
class-correct target recall selects the checkpoint, without opening test data.
`--smoke --epochs 1` is an execution check only. Images are cached in RAM only.
No mosaic is used because other plates in a source image may be unlabelled.
The paired pilot measures geometric and class-correct recall at IoU 0.5;
unmatched predictions are reported separately and are not certified false positives.

## Frozen actual-crop evaluation

`tools.regional_experiments.evaluate` measures the selected detector with the
existing specialist OCRs, using oracle region, separate classifier and detector
region. A missed target counts as an OCR failure. It exports a checked ONNX graph.

`tools.regional_experiments.evaluate_ctc` evaluates D0-U, D1-U and D1-M on CPU
without competing with GPU training. Supply `--ocr-run NAME CHECKPOINT` for each
frozen experimental recognizer and `--ocr-root` for the sibling experiment code.
It computes shared features once per crop, then diagnostic oracle/detector/self
head predictions. These counterfactual evaluation loops are not latency claims.
Both evaluators use IoU matching to the annotated target; they retain the weak
annotation and historical-selection limitations above, and save no cropped photos.

## Extend a frozen test without retraining

`extend_test` retains every base manifest row, including train/dev, and adds only
previously unused OCR regression groups. It rejects source frames shared with
detector train/dev and repeated test frames/groups, then fills regional quotas
in opaque-id order. Failed crop matching is skipped without consulting model
predictions. Insufficient independent records raises an error instead of
duplicating images or borrowing from train/dev.

```bash
python -m tools.regional_experiments.extend_test \
  --base-manifest "$BASE_BOX_MANIFEST" --ocr-manifest "$OCR_MANIFEST" \
  --crop-log "$CROP_LOG" --datasets-root "$DATASETS_ROOT" \
  --counts 900 300 150 --output "$EXPANDED_BOX_DIR"
```

The requested 1,350-record extension contains 900 CIS, 300 China and 150 Mongolia,
including the original 450. Model weights, thresholds and v2 text labels stay
frozen. Report both sample-weighted accuracy and equal-region macro accuracy;
the new composition is not comparable to the old balanced micro score alone.

## Repair regional routing with Russian full frames

The original regional detector training lacked Russia. The user identifies
`AUTO.RIA` as Russian full-frame data; its single-class YOLO boxes supply all
targets, including multi-plate frames. `russia_manifest` combines 6,000 source
train and 600 source val frames with existing regional replay. The full source
test and previous 1,350-frame regression remain held out. Country is supplied
at dataset level, not inferred from OCR predictions. Plate text is not needed
for this regional classification task and remains unannotated in AUTO.RIA.

The builder hashes original files, decoded pixels and full-frame dHash, closes
links transitively, rejects cross-split components, and selects ascending file
hash/path without predictions. Exact-dHash grouping is a conservative duplicate
check, not vehicle-identity certification. All source photos remain in place.
`--inventory` can reuse a freshly generated immutable source inventory; do not
reuse stale hashes after source changes. The training reader verifies each
selected image's file hash before decoding.

```bash
python -m tools.regional_experiments.russia_manifest \
  --base-manifest "$EXPANDED_BOX_MANIFEST" --datasets-root "$DATASETS_ROOT" \
  --output "$RUSSIA_DATA_DIR"
python -m tools.regional_experiments.train_region_branch \
  --manifest "$RUSSIA_DATA_DIR/train_dev.json" --datasets-root "$DATASETS_ROOT" \
  --checkpoint "$ORIGINAL_ONE_CLASS_CHECKPOINT" --output "$RUSSIA_RUN_DIR"
```

The repair starts from the original one-class plate detector. Only
`head.cls_convs` and `head.cls_preds` train; all backbone, objectness and box
parameters **and BatchNorm buffers** stay frozen. A final hash assertion checks
that invariant. Classification scores can still change post-NMS recall, so the
development selection gate permits at most one percentage point recall loss
against the starting detector in each of RU, other CIS, CN and MN. Among eligible
epochs, equal-stratum found-and-correct-region recall chooses `best.pt`.
Defaults are 20 epochs, patience 6, batch 32, AdamW lr 0.001 with cosine decay,
seed 20261204, 640px input, confidence 0.25/NMS 0.45, TF32 disabled.
No test records are accepted by the training CLI. No eligible checkpoint means
an explicit failure, not silent promotion. `--smoke --epochs 1
--max-recall-drop 1` is an execution-only check, never the quality gate.

Training preserves every target per frame and caches resized images in RAM only.
The selected checkpoint is exported to checked ONNX. Runtime defaults and the
separate EfficientNet crop classifier are unchanged. Compare the repaired D1
with the old D1, current detector and classifier control on held-out Russian and
existing non-Russian tests before making any deployment decision. Historical
pretraining exposure is still not independently excluded.

If classification-only development results remain inadequate, `--scope all`
allows the entire detector to adapt; the frozen-localization assertion then does
not apply, but the per-stratum geometry gate still does. `--sampling strata`
draws seeded, equally weighted RU/other-CIS/CN/MN samples with replacement for
one manifest-sized epoch. Dataset and production-test proportions do not change.
For this full adaptation use `--lr 0.0001`; the default 0.001 is for the small
classification-only branch. Select the training scope on development evidence,
never the held-out test. Record rejected/aborted trials as such.
