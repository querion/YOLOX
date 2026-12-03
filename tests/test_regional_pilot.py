"""Detector geometry and class output contracts."""

import numpy as np
import torch

from tools.regional_experiments.pilot import iou, make_model, prepare


def test_letterbox_preserves_raw_pixels_and_box_coordinates():
    image = np.full((100, 200, 3), 200, dtype=np.uint8)
    x, box = prepare(image, [20, 10, 100, 50], 320)
    assert x.shape == (3, 320, 320)
    assert x[:, 0, 0].tolist() == [200, 200, 200]
    assert x[:, -1, -1].tolist() == [114, 114, 114]
    assert np.allclose(box, [32, 16, 160, 80])
    assert torch.allclose(iou(torch.tensor([[0., 0., 10., 10.], [10., 10., 20., 20.]]), torch.tensor([0., 0., 10., 10.])), torch.tensor([1., 0.]))


def test_regional_model_changes_only_class_output_width():
    torch.set_num_threads(2)
    with torch.inference_mode():
        one = make_model(1).eval()(torch.zeros(1, 3, 64, 64))
        three = make_model(3).eval()(torch.zeros(1, 3, 64, 64))
    assert one.shape == (1, 84, 6)
    assert three.shape == (1, 84, 8)
