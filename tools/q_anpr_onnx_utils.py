#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""Shared ONNX inference utilities for YOLOX-Nano ANPR models."""

import cv2
import numpy as np


COCO_VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck


def preprocess(img, input_size=(640, 640)):
    """Resize and pad image to input_size, return blob and resize scale."""
    h, w = img.shape[:2]
    scale = min(input_size[0] / h, input_size[1] / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = np.full((input_size[0], input_size[1], 3), 114, dtype=np.uint8)
    padded[:nh, :nw, :] = resized
    padded = padded.transpose(2, 0, 1).astype(np.float32)
    return np.expand_dims(padded, 0), scale


def decode_outputs(outputs, input_size=(640, 640)):
    """Decode YOLOX raw outputs to [cx, cy, w, h, obj, class0, ...]."""
    outputs = outputs[0]
    grids = []
    expanded_strides = []
    strides = [8, 16, 32]
    hsizes = [input_size[0] // stride for stride in strides]
    wsizes = [input_size[1] // stride for stride in strides]

    for stride, hsize, wsize in zip(strides, hsizes, wsizes):
        xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        shape = grid.shape[:2]
        expanded_strides.append(np.full((*shape, 1), stride))

    grids = np.concatenate(grids, 1)
    expanded_strides = np.concatenate(expanded_strides, 1)

    outputs[..., :2] = (outputs[..., :2] + grids) * expanded_strides
    outputs[..., 2:4] = np.exp(outputs[..., 2:4]) * expanded_strides
    return outputs


def nms(boxes, scores, nms_thr=0.65):
    """Greedy NMS for xyxy boxes."""
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= nms_thr)[0]
        order = order[inds + 1]
    return keep


def postprocess(outputs, num_classes=80, conf_thre=0.25, nms_thre=0.65, scale=1.0):
    """Decode YOLOX outputs and apply NMS.

    Returns list of [x1, y1, x2, y2, score, class_id] in original image
    coordinates when ``scale`` is passed from ``preprocess``.
    """
    predictions = decode_outputs(outputs, input_size=(640, 640))

    # Convert cx,cy,w,h -> x1,y1,x2,y2
    boxes = predictions[:, :4].copy()
    boxes[:, 0] = predictions[:, 0] - predictions[:, 2] / 2.0
    boxes[:, 1] = predictions[:, 1] - predictions[:, 3] / 2.0
    boxes[:, 2] = predictions[:, 0] + predictions[:, 2] / 2.0
    boxes[:, 3] = predictions[:, 1] + predictions[:, 3] / 2.0

    if scale != 1.0:
        boxes /= scale

    obj_scores = predictions[:, 4:5]
    class_scores = predictions[:, 5 : 5 + num_classes]
    scores = obj_scores * class_scores
    cls_scores = np.max(scores, axis=1)
    cls_ids = np.argmax(scores, axis=1)

    conf_mask = cls_scores >= conf_thre
    boxes = boxes[conf_mask]
    scores = cls_scores[conf_mask]
    cls_ids = cls_ids[conf_mask]

    dets = []
    for cls in np.unique(cls_ids):
        cls_mask = cls_ids == cls
        cls_boxes = boxes[cls_mask]
        cls_scores = scores[cls_mask]
        keep = nms(cls_boxes, cls_scores, nms_thre)
        for k in keep:
            dets.append([*cls_boxes[k].tolist(), float(cls_scores[k]), int(cls)])
    return dets


def filter_vehicle_classes(dets, class_ids=None):
    """Filter detections to keep only COCO vehicle classes."""
    if class_ids is None:
        class_ids = COCO_VEHICLE_CLASSES
    return [d for d in dets if int(d[5]) in class_ids]
