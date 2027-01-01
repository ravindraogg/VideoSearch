import math
import warnings

import cv2
from PIL import Image


def samples(path, rate, stats):
    """Walk the decoder once, retaining the nearest frame on each sample tick."""
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read frame rate for {path}")
        tick = 0
        previous = last_sample = -1
        last = None
        previous_ms = -1
        origin_ms = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if origin_ms is None and math.isfinite(ms):
                origin_ms = ms - 1000 * pos / fps
            timestamp = ((ms - origin_ms) / 1000
                         if math.isfinite(ms) and ms > previous_ms else pos / fps)
            previous_ms = ms
            previous, last = pos, frame
            if timestamp + 0.5 / fps >= tick / rate:
                yield pos, timestamp, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                tick = math.floor((timestamp + 0.5 / fps) * rate) + 1
                last_sample = pos
        if last is None:
            raise ValueError(f"No decodable frames in {path}")
        if expected > previous + 1:
            warnings.warn(f"{path}: decoding ended at {previous+1} of {expected} frames")
        if previous != last_sample:
            yield previous, timestamp, Image.fromarray(cv2.cvtColor(last, cv2.COLOR_BGR2RGB))
        stats.update(fps=fps, decoded_frames=previous+1, declared_frames=expected,
                     duration_s=timestamp+1/fps, width=last.shape[1], height=last.shape[0])
    finally:
        cap.release()


def frame_regions(image):
    """Return (region_id, box, crop_image) views covering the full frame."""
    w, h = image.size
    views = [("global", (0, 0, w, h), image)]
    if w == h:
        return views
    if w > h:
        side = h
        if w <= 2 * side:
            boxes = [("left", (0, 0, side, side)), ("right", (w - side, 0, w, side))]
        else:
            count = math.ceil(w / side)
            boxes = [(f"tile_{i}", (x := round(i * (w - side) / (count - 1)), 0, x + side, side))
                     for i in range(count)]
    else:
        side = w
        if h <= 2 * side:
            boxes = [("top", (0, 0, side, side)), ("bottom", (0, h - side, side, h))]
        else:
            count = math.ceil(h / side)
            boxes = [(f"tile_{i}", (0, y := round(i * (h - side) / (count - 1)), side, y + side))
                     for i in range(count)]
    for region_id, box in boxes:
        views.append((region_id, box, image.crop(box)))
    return views
