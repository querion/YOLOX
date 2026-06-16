#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""Prepare Qdataset_vehicles from NOI and DETRAC COCO sources."""

import argparse
import json
import shutil
from pathlib import Path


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
