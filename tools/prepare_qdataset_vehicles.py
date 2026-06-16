#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""Prepare Qdataset_vehicles from NOI and DETRAC COCO sources."""

import argparse
import json
import shutil
import warnings
from collections import Counter
from pathlib import Path

from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit


TARGET_CATEGORIES = {
    "car": 0,
    "bus": 1,
    "truck": 2,
    "van": 3,
}

NOI_MAPPING = {
    "car": "car",
    "car_ahead": "car",
    "bus": "bus",
    "truck": "truck",
}

DETRAC_MAPPING = {
    "car": "car",
    "bus": "truck",
    "van": "bus",
    "truck": "van",
}


def remap_categories(annotations, source_id_to_name, source_to_target, name_to_target_id):
    """Remap source category IDs to target IDs according to mappings."""
    remapped = []
    for ann in annotations:
        source_name = source_id_to_name.get(ann["category_id"])
        if source_name is None:
            continue
        target_name = source_to_target.get(source_name)
        if target_name is None:
            continue
        target_id = name_to_target_id.get(target_name)
        if target_id is None:
            continue
        new_ann = ann.copy()
        new_ann["category_id"] = target_id
        remapped.append(new_ann)
    return remapped


def filter_dataset(images, annotations):
    """Drop images with no remaining annotations."""
    image_ids_with_annotations = {ann["image_id"] for ann in annotations}
    kept_images = [img for img in images if img["id"] in image_ids_with_annotations]
    return kept_images, annotations


def dominant_class_split(images, annotations, train_frac=0.8, val_frac=0.1, seed=42):
    """Split images into train/val/test stratified by dominant category.

    Stratification is best-effort. If a requested split is too small to contain
    at least one example of every class, the split falls back to a non-stratified
    ``ShuffleSplit`` and emits a ``UserWarning``.
    """
    if train_frac <= 0 or val_frac <= 0:
        raise ValueError("train_frac and val_frac must be positive")
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must be less than 1")

    image_id_to_anns = {}
    for ann in annotations:
        image_id_to_anns.setdefault(ann["image_id"], []).append(ann)

    labels = []
    for img in images:
        anns = image_id_to_anns.get(img["id"], [])
        if not anns:
            # Fallback label for images without annotations.
            # filter_dataset normally removes such images before splitting.
            labels.append(-1)
        else:
            counts = Counter(a["category_id"] for a in anns)
            labels.append(counts.most_common(1)[0][0])

    indices = list(range(len(images)))
    test_frac = 1.0 - train_frac - val_frac

    def _split(X, y, test_size):
        try:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            return next(sss.split(X, y))
        except ValueError as exc:
            msg = str(exc)
            if (
                "The least populated class" in msg
                or "test_size=" in msg
                or "train_size=" in msg
                or "should be greater or equal to the number of classes" in msg
                or "resulting train set will be empty" in msg
            ):
                warnings.warn(
                    f"Falling back to non-stratified split because stratification is not possible: {exc}",
                    UserWarning,
                    stacklevel=2,
                )
                ss = ShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
                return next(ss.split(X))
            raise

    # First split off test
    train_val_idx, test_idx = _split(indices, labels, test_frac)

    train_val_labels = [labels[i] for i in train_val_idx]
    val_relative_size = val_frac / (train_frac + val_frac)
    train_idx, val_idx = _split(train_val_idx, train_val_labels, val_relative_size)

    image_ids = [img["id"] for img in images]
    train_ids = [image_ids[train_val_idx[i]] for i in train_idx]
    val_ids = [image_ids[train_val_idx[i]] for i in val_idx]
    test_ids = [image_ids[i] for i in test_idx]
    return train_ids, val_ids, test_ids
