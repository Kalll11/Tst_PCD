import cv2
import numpy as np

DEFAULT = dict(diff_thr=25, occ_thr=0.20, p_lo=5, p_hi=95,
               canny_lo=50, canny_hi=150, match_px=1)
K3 = np.ones((3, 3), np.uint8)
BASELINE_FLAGS = dict(use_norm=False, use_edge=False, use_morph=False)


def poly_mask(shape, polys):
    m = np.zeros(shape, np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.array(p, np.int32)], 255)
    return m


def normalize(gray, area, p_lo, p_hi):
    """Regangan P5-P95 dari piksel di dalam 4 poligon, lalu di-clip; foto dan acuan masing-masing."""
    lo, hi = np.percentile(gray[area > 0], [p_lo, p_hi])
    if hi <= lo:                       # cadangan bila P5 = P95
        return gray.copy()
    out = (gray.astype(np.float32) - lo) * 255.0 / (hi - lo)
    return np.clip(out, 0, 255).astype(np.uint8)


def change_mask(g, ref, thr):
    return ((cv2.absdiff(g, ref) > thr).astype(np.uint8)) * 255


def edge_mask(g, ref, lo, hi, match_px):
    """Tepi baru = tepi foto tanpa tepi acuan dalam match_px piksel, lalu dilasi 3x3."""
    e, er = cv2.Canny(g, lo, hi), cv2.Canny(ref, lo, hi)
    k = 2 * match_px + 1
    near = cv2.dilate(er, np.ones((k, k), np.uint8))
    return cv2.dilate(cv2.bitwise_and(e, cv2.bitwise_not(near)), K3)


def predict_photo(gray, ref, polys, cfg=None, use_norm=True, use_edge=True, use_morph=True):
    """gray, ref: grayscale uint8 1280x720; polys: list poligon [[x, y], ...].
    Mengembalikan (list per petak berisi ratio dan occupied, mask akhir)."""
    c = {**DEFAULT, **(cfg or {})}
    area = poly_mask(gray.shape, polys)
    if use_norm:
        gray = normalize(gray, area, c["p_lo"], c["p_hi"])
        ref = normalize(ref, area, c["p_lo"], c["p_hi"])
    mask = change_mask(gray, ref, c["diff_thr"])
    if use_edge:
        mask = cv2.bitwise_or(mask, edge_mask(gray, ref, c["canny_lo"],
                                              c["canny_hi"], c["match_px"]))
    if use_morph:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, K3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, K3)
    out = []
    for p in polys:
        pm = poly_mask(gray.shape, [p])
        ratio = cv2.countNonZero(cv2.bitwise_and(mask, pm)) / max(cv2.countNonZero(pm), 1)
        out.append(dict(ratio=float(ratio), occupied=bool(ratio >= c["occ_thr"])))
    return out, mask
