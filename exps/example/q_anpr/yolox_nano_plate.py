#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

from pathlib import Path

from exps.default.yolox_nano import Exp as NanoExp


class Exp(NanoExp):
    def __init__(self):
        super(Exp, self).__init__()
        self.num_classes = 1
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.random_size = (15, 25)
        self.eval_interval = 1
        self.data_num_workers = 0  # Windows multiprocessing compatibility
        self.exp_name = Path(__file__).stem
        self.data_dir = str(
            Path(__file__).resolve().parents[4]
            / "PP-YOLOE-Detection"
            / "dataset"
            / "Qdataset_plate"
        )
        self.train_ann = "instances_train.json"
        self.val_ann = "instances_val.json"
        self.test_ann = "instances_test.json"
        # We handle history checkpoints manually every 5 epochs
        self.save_history_ckpt = False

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
            name="valid/images" if not testdev else "test/images",
            img_size=self.test_size,
            preproc=ValTransform(legacy=legacy),
        )

    def get_trainer(self, args):
        from yolox.core import Trainer

        class PlateTrainer(Trainer):
            def __init__(self, exp, args):
                super().__init__(exp, args)
                self._last_ap = 0.0

            def evaluate_and_save_model(self):
                from yolox.utils import is_parallel

                if self.use_model_ema:
                    evalmodel = self.ema_model.ema
                else:
                    evalmodel = self.model
                    if is_parallel(evalmodel):
                        evalmodel = evalmodel.module

                from yolox.utils import adjust_status
                with adjust_status(evalmodel, training=False):
                    (ap50_95, ap50, summary), predictions = self.exp.eval(
                        evalmodel, self.evaluator, self.is_distributed, return_outputs=True
                    )

                self._last_ap = ap50_95
                update_best_ckpt = ap50_95 > self.best_ap
                self.best_ap = max(self.best_ap, ap50_95)

                if self.rank == 0:
                    from loguru import logger
                    logger.info("\n" + summary)
                from yolox.utils import synchronize
                synchronize()

                self.save_ckpt("last_epoch", update_best_ckpt, ap=ap50_95)

            def after_epoch(self):
                super().after_epoch()
                if (self.epoch + 1) % 5 == 0 and self.rank == 0:
                    self.save_ckpt(f"epoch_{self.epoch + 1}", ap=self._last_ap)

        return PlateTrainer(self, args)
