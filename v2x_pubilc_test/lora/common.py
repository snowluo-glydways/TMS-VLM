"""Shared by train.py / eval_cls.py: prompt, GT loading, image preprocessing, target serialisation.

Task: 2-class (vehicle / pedestrian) 2D detection on Constellation (pre-transformation view), images upscaled 2x.
Training and evaluation use the SAME image pipeline as the vLLM requests (2x INTER_CUBIC -> JPEG q92), so the
model sees identical pixels in both.
"""
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                         # ~/TMS-VLM
DATA = HERE.parent / "data" / "constellation_pre"  # images/{train,val}, labels/{train,val}
MODEL = ROOT / "models" / "Qwen3.8-27B"
CLASSES = ["vehicle", "pedestrian"]               # YOLO ids 0, 1
UPSCALE = 2.0

PROMPT = (
    "Detect every vehicle (car, truck, bus, van, motorcycle, bicycle) and every pedestrian (any person on foot: "
    "standing, walking, running, partly visible or far away) in this traffic-camera image. "
    'Return a JSON array where each element is {"bbox_2d": [x1, y1, x2, y2], "label": "vehicle"} or '
    '{"bbox_2d": [x1, y1, x2, y2], "label": "pedestrian"}. '
    "Coordinates are relative to the image on a 0-1000 scale (top-left 0,0). "
    "Return [] if there are none. Output only the JSON array."
)


# JEV-style prompts, 2-class version of ../../tms_vlm/detect.py (PROMPT_JEV_BOXES / PROMPT_JEV_VERIFY)
PROMPT_JEV_BOXES = (
    "Detect every vehicle (car, truck, bus, van, motorcycle, bicycle) and every pedestrian (any person on foot: "
    "standing, walking, running, partly visible or far away) in this traffic-camera image. Output only a JSON array "
    "of boxes [[x1, y1, x2, y2], ...] with coordinates on a 0-1000 scale relative to the image (top-left 0,0). "
    "Output [] if none."
)
PROMPT_JEV_VERIFY = (
    "Look at the region with 0-1000 relative coordinates [{x1}, {y1}, {x2}, {y2}] in this image. "
    "What is in that region? Answer with exactly one word: vehicle, pedestrian, or none."
)


def load_gt(split, image_name):
    """-> list of {"box": [x1,y1,x2,y2] on 0-1000, "label": "vehicle"|"pedestrian"}"""
    out = []
    lab = DATA / "labels" / split / (Path(image_name).stem + ".txt")
    if not lab.exists():
        return out
    for line in open(lab):
        p = line.split()
        if len(p) != 5:
            continue
        c = int(float(p[0])); x, y, w, h = map(float, p[1:])
        box = [max(0.0, (x - w / 2) * 1000), max(0.0, (y - h / 2) * 1000),
               min(1000.0, (x + w / 2) * 1000), min(1000.0, (y + h / 2) * 1000)]
        out.append({"box": box, "label": CLASSES[c]})
    return out


def load_image_bgr(split, image_name, upscale=UPSCALE):
    im = cv2.imread(str(DATA / "images" / split / image_name))
    if upscale != 1:
        im = cv2.resize(im, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    return im


def jpeg_roundtrip_rgb(im_bgr, quality=92):
    """Exactly what tms_vlm.detect.encode_frame sends to vLLM, decoded back (for training)."""
    ok, buf = cv2.imencode(".jpg", im_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def target_text(gts):
    """Assistant answer for training: raster order (top-to-bottom, left-to-right), integer 0-1000 coords."""
    objs = sorted(gts, key=lambda g: (round((g["box"][1] + g["box"][3]) / 2 / 20), g["box"][0]))
    return json.dumps([{"bbox_2d": [int(round(v)) for v in g["box"]], "label": g["label"]} for g in objs])


def jev_target_text(gts):
    """JEV box-only answer: same raster order as target_text, bare [[x1, y1, x2, y2], ...]."""
    objs = sorted(gts, key=lambda g: (round((g["box"][1] + g["box"][3]) / 2 / 20), g["box"][0]))
    return json.dumps([[int(round(v)) for v in g["box"]] for g in objs])
