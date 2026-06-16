#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

from pathlib import Path

from exps.default.yolox_nano import Exp as NanoExp


class Exp(NanoExp):
    def __init__(self):
        super(Exp, self).__init__()
        self.num_classes = 4
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.random_size = (15, 25)
        self.exp_name = Path(__file__).stem
        self.data_dir = str(
            Path(__file__).resolve().parents[4]
            / "Q-ANPR"
            / "datasets"
            / "Qdataset_vehicles"
        )
        self.train_ann = "train/instances_train.json"
        self.val_ann = "val/instances_val.json"
        self.test_ann = "test/instances_test.json"

    def get_dataset(self, cache: bool = False, cache_type: str = "ram"):
        from yolox.data import COCODataset, TrainTransform

        return COCODataset(
            data_dir=self.data_dir,
            json_file=self.train_ann,
            name="train/images",
            img_size=self.input_size,
            preproc=TrainTransform(
                max_labels=50,
                flip_prob=self.flip_prob,
                hsv_prob=self.hsv_prob,
            ),
            cache=cache,
            cache_type=cache_type,
        )

    def get_eval_dataset(self, **kwargs):
        from yolox.data import COCODataset, ValTransform

        testdev = kwargs.get("testdev", False)
        legacy = kwargs.get("legacy", False)
        return COCODataset(
            data_dir=self.data_dir,
            json_file=self.val_ann if not testdev else self.test_ann,
            name="val/images" if not testdev else "test/images",
            img_size=self.test_size,
            preproc=ValTransform(legacy=legacy),
        )
