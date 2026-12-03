"""Crop/source linkage rejects ambiguous and unrelated photos."""

import numpy as np

from tools.regional_experiments.recover import locate_crop, source_key


def test_recovers_exact_box_without_image_writes():
    image = np.random.default_rng(42).integers(0, 256, (100, 200), dtype=np.uint8)
    before = image.copy()
    result = locate_crop(image, image[20:40, 60:120].copy())
    assert result['bbox_xyxy'] == [60, 20, 120, 40]
    assert np.array_equal(before, image)


def test_rejects_repeated_locations_and_flat_images():
    rng = np.random.default_rng(42)
    crop = rng.integers(0, 256, (20, 40), dtype=np.uint8)
    image = np.zeros((100, 200), dtype=np.uint8)
    image[10:30, 10:50] = crop
    image[70:90, 150:190] = crop
    assert locate_crop(image, crop) is None
    assert locate_crop(image, np.zeros((20, 40), dtype=np.uint8)) is None
    assert locate_crop(None, crop) is None


def test_mongolia_source_aliases_do_not_change_other_countries():
    assert source_key('mongolia', '1234_ХОY') == source_key('mongolia', '1234ХОҮ')
    assert source_key('china', '京A1234Y') != source_key('china', '京A1234Ү')
