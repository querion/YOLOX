"""Protect held-out frames, all plate targets, and frozen localization tensors."""

import numpy as np
import pytest
import torch

from tools.regional_experiments.pilot import make_model
from tools.regional_experiments.russia_manifest import (
    group_rows,
    keys,
    parse_yolo,
    select,
)
from tools.regional_experiments.train_region_branch import (
    freeze_localization,
    frozen_hash,
    match,
    training_mode,
    sample_order,
)


def row(file, pixel, perceptual):
    return {
        "source_file_sha256": file,
        "pixel_sha256": pixel,
        "dhash64": perceptual,
        "image_path": file,
    }


def test_transitive_group_blocks_indirect_test_overlap():
    test = row("a", "1", "x")
    bridge = row("b", "1", "y")
    candidate = row("c", "3", "y")
    clean = row("d", "4", "z")
    group_rows([test, bridge, candidate, clean])
    selected, _ = select([candidate, clean], 1, keys(test))
    assert selected == [clean]
    with pytest.raises(ValueError):
        select([bridge, candidate], 1, keys(test))


def test_all_targets_retained_and_bad_class_rejected():
    targets = parse_yolo("0 .25 .5 .2 .4\n0 .75 .5 .2 .4", 100, 50)
    assert len(targets) == 2
    assert targets[0]["bbox_xyxy"] == pytest.approx([15, 15, 35, 35])
    with pytest.raises(ValueError):
        parse_yolo("1 .5 .5 .2 .2", 100, 50)


def test_matching_cannot_double_count_and_reassigns_ambiguous_boxes():
    predicted = torch.tensor([[2.0, 0, 12, 10], [0, 0, 7, 10]])
    targets = torch.tensor([[0.0, 0, 10, 10], [4, 0, 14, 10]])
    assert set(match(predicted, targets)) == {(0, 1), (1, 0)}
    assert len(match(targets[:1].repeat(2, 1), targets[:1])) == 1


def test_training_step_preserves_frozen_parameters_and_batchnorm():
    torch.set_num_threads(2)
    torch.manual_seed(4)
    model = make_model(3)
    freeze_localization(model)
    initial = frozen_hash(model)
    classifier = model.head.cls_preds[0].weight.detach().clone()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.001
    )
    training_mode(model)
    images = torch.from_numpy(
        np.random.default_rng(4).integers(0, 256, (2, 3, 64, 64), dtype=np.uint8)
    ).float()
    labels = torch.tensor(
        [
            [[0.0, 20, 20, 16, 8], [1, 45, 45, 14, 8]],
            [[2, 32, 32, 20, 8], [0, 0, 0, 0, 0]],
        ]
    )
    loss = model(images, labels)["total_loss"]
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    assert frozen_hash(model) == initial
    assert not torch.equal(model.head.cls_preds[0].weight, classifier)


def test_stratum_sampling_is_seeded_and_does_not_follow_majority_prevalence():
    rows = [{"stratum": "ru"}] * 9000 + [
        {"stratum": s} for s in ("cis", "cn", "mn") for _ in range(1000)
    ]
    first = sample_order(rows, torch.Generator().manual_seed(4), "strata")
    second = sample_order(rows, torch.Generator().manual_seed(4), "strata")
    assert torch.equal(first, second)
    assert (
        0.23
        < sum(rows[i]["stratum"] == "ru" for i in first.tolist()) / len(first)
        < 0.27
    )
