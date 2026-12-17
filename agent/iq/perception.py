"""Scene perception for the PAIPER sandbox.

Input : top RGB (1280x720) + 16-bit top depth map from the sandbox.
Output: an object map (colour blobs with pixel centroid, bbox, area and
mean depth), plus an annotated image for quick human review.

Pure numpy + scipy, no OpenCV dependency, so it also runs on the team's
laptops without heavy installs.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

# Hue buckets (degrees) used to name colours.
COLOR_BUCKETS = [
    ("red", [(340, 360), (0, 18)]),
    ("orange", [(18, 45)]),
    ("yellow", [(45, 75)]),
    ("green", [(90, 160)]),
    ("blue", [(200, 260)]),
    ("purple", [(260, 320)]),
]

MIN_BLOB_AREA = 400          # px^2; anything smaller is noise
SAT_MIN = 60                 # reject grey / white
VAL_MIN = 50                 # reject shadows / dark


def rgb_to_hsv(rgb: np.ndarray):
    """Vectorised RGB -> (hue 0-360, sat 0-255, val 0-255)."""
    rgb = rgb.astype(np.int32)
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    delta = mx - mn
    sat = np.where(mx > 0, (delta * 255) // np.maximum(mx, 1), 0)
    hue = np.zeros_like(mx, dtype=np.float64)
    safe = np.maximum(delta, 1)
    # red is max
    m_r = (mx == rgb[..., 0]) & (delta > 0)
    m_g = (mx == rgb[..., 1]) & (delta > 0) & ~m_r
    m_b = (mx == rgb[..., 2]) & (delta > 0) & ~m_r & ~m_g
    hue[m_r] = (60.0 * ((rgb[..., 1] - rgb[..., 2]) / safe))[m_r] % 360
    hue[m_g] = (60.0 * ((rgb[..., 2] - rgb[..., 0]) / safe) + 120)[m_g]
    hue[m_b] = (60.0 * ((rgb[..., 0] - rgb[..., 1]) / safe) + 240)[m_b]
    return hue, sat, mx


def color_masks(rgb: np.ndarray) -> dict:
    hue, sat, val = rgb_to_hsv(rgb)
    ok = (sat >= SAT_MIN) & (val >= VAL_MIN)
    masks = {}
    for name, ranges in COLOR_BUCKETS:
        m = np.zeros(hue.shape, dtype=bool)
        for lo, hi in ranges:
            if lo <= hi:
                m |= (hue >= lo) & (hue < hi)
            else:  # wrap around 360
                m |= (hue >= lo) | (hue < hi)
        masks[name] = m & ok
    return masks


def extract_blobs(mask: np.ndarray, min_area: int = MIN_BLOB_AREA):
    lab, n = ndimage.label(mask)
    blobs = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(ys) < min_area:
            continue
        blobs.append({
            "area_px": int(len(ys)),
            "cx": float(xs.mean()), "cy": float(ys.mean()),
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        })
    return blobs


def mean_depth(depth: np.ndarray, blob: dict, margin: int = 2) -> float:
    x0, y0, x1, y1 = blob["bbox"]
    x0, y0 = max(0, x0 - margin), max(0, y0 - margin)
    x1, y1 = min(depth.shape[1] - 1, x1 + margin), min(depth.shape[0] - 1, y1 + margin)
    patch = depth[y0:y1 + 1, x0:x1 + 1].astype(np.float64)
    valid = patch[patch > 0]
    return float(valid.mean()) if valid.size else 0.0


def classify(blob: dict, table_depth: float) -> str:
    """'plateau' for the big flat blob, 'cube' for raised compact blobs,
    'other' otherwise. Size (small/large) is resolved by the caller from
    height_mm once several cubes are known."""
    area = blob["area_px"]
    h = blob["height_mm"]
    if area > 3000 and h < 8.0:
        return "plateau"
    if h > 5.0 and area < 3000:
        return "cube"
    return "other"


def parse_scene(rgb_path: str, depth_path: str, out_dir: str = None):
    out_dir = out_dir or OUT_DIR
    rgb = np.array(Image.open(rgb_path).convert("RGB"))
    depth = np.array(Image.open(depth_path))

    os.makedirs(out_dir, exist_ok=True)
    table_depth = float(np.percentile(depth[depth > 0], 90))
    objects = []
    for name, mask in color_masks(rgb).items():
        for blob in extract_blobs(mask):
            blob["color"] = name
            blob["mean_depth_raw"] = round(mean_depth(depth, blob), 1)
            # Height above the table plane discriminates small vs large cubes:
            # the closest pixels of a blob are its top surface.
            x0, y0, x1, y1 = blob["bbox"]
            patch = depth[y0:y1 + 1, x0:x1 + 1]
            valid = patch[patch > 0]
            top_depth = float(np.percentile(valid, 10)) if valid.size else table_depth
            blob["height_mm"] = round(table_depth - top_depth, 1)
            blob["kind"] = classify(blob, table_depth)
            objects.append(blob)

    # sort by area: plateaux (trays) should be much bigger than cubes
    objects.sort(key=lambda o: -o["area_px"])
    annotated = annotate(rgb, objects)
    annotated.save(os.path.join(out_dir, "scene_annotated.png"))

    with open(os.path.join(out_dir, "scene.json"), "w") as f:
        json.dump({"image_size": [int(rgb.shape[1]), int(rgb.shape[0])],
                   "objects": objects}, f, indent=2)
    return objects


def annotate(rgb: np.ndarray, objects) -> Image.Image:
    im = Image.fromarray(rgb).convert("RGB")
    d = ImageDraw.Draw(im)
    for o in objects:
        x0, y0, x1, y1 = o["bbox"]
        d.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=3)
        label = f"{o['color']} #{o['area_px']}px d{o['mean_depth_raw']:.0f}"
        ty = y0 - 16 if y0 > 20 else y1 + 4
        d.text((x0 + 2, ty), label, fill=(255, 255, 0))
    return im


if __name__ == "__main__":
    rgb_path = sys.argv[1] if len(sys.argv) > 1 else "agent/iq/samples/top_rgb.png"
    depth_path = sys.argv[2] if len(sys.argv) > 2 else "agent/iq/samples/top_depth.bin"
    objs = parse_scene(rgb_path, depth_path)
    print(f"{len(objs)} blobs:")
    for o in objs:
        print(f"  {o['color']:7} area={o['area_px']:6} centroid=({o['cx']:.0f},{o['cy']:.0f}) "
              f"bbox={o['bbox']} depth_raw={o['mean_depth_raw']}")
