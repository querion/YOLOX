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
