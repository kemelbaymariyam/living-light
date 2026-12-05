"""Classical line conditions (OpenCV/numpy only): Canny, XDoG, sketch-like. White lines on black, uint8 0/255."""
import cv2
import numpy as np

CANNY_THRESHOLDS = ((100, 200), (64, 128), (128, 248), (160, 240))
CANNY_WEIGHTS = (0.5, 0.2, 0.2, 0.1)
TYPE_WEIGHTS = {"canny": 0.4, "xdog": 0.3, "sketch": 0.3}
# XDoG ranges (verified visually on outputs/controlnet-strong/data/condition-sheet-xdog.png).
XDOG_SIGMA = (0.9, 1.8)
XDOG_K = (1.5, 1.8)
XDOG_TAU = 0.98
XDOG_EPS = (-0.010, 0.010)
XDOG_PHI = (40.0, 160.0)


def canny(gray, rng, thresholds=None, blur=None):
    if thresholds is None:
        thresholds = CANNY_THRESHOLDS[rng.choice(len(CANNY_THRESHOLDS), p=CANNY_WEIGHTS)]
    if blur is None:
        blur = rng.uniform(0.0, 1.5) if rng.random() < 0.5 else 0.0
    if blur > 0.05:
        gray = cv2.GaussianBlur(gray, (0, 0), blur)
    return cv2.Canny(gray, *thresholds), {"type": "canny", "thresholds": list(thresholds), "blur": round(float(blur), 3)}


def xdog(gray, rng=None, sigma=None, k=None, eps=None, phi=None, min_area=6):
    if rng is not None:
        sigma = rng.uniform(*XDOG_SIGMA) if sigma is None else sigma
        k = rng.uniform(*XDOG_K) if k is None else k
        eps = rng.uniform(*XDOG_EPS) if eps is None else eps
        phi = rng.uniform(*XDOG_PHI) if phi is None else phi
    image = gray.astype(np.float32) / 255.0
    g1 = cv2.GaussianBlur(image, (0, 0), sigma)
    g2 = cv2.GaussianBlur(image, (0, 0), sigma * k)
    dog = g1 - XDOG_TAU * g2
    tone = np.where(dog >= eps, 1.0, 1.0 + np.tanh(phi * (dog - eps)))
    lines = (tone < 0.5).astype(np.uint8) * 255
    lines = remove_small(lines, min_area)
    return lines, {"type": "xdog", "sigma": round(float(sigma), 3), "k": round(float(k), 3), "tau": XDOG_TAU,
                   "eps": round(float(eps), 4), "phi": round(float(phi), 1)}


def remove_small(lines, min_area):
    count, labels, stats, _ = cv2.connectedComponentsWithStats((lines > 0).astype(np.uint8), connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return (keep[labels] * 255).astype(np.uint8)


def sketch(gray, rng):
    if rng.random() < 0.5:
        base, info = canny(gray, rng)
    else:
        base, info = xdog(gray, rng)
    min_area = int(rng.integers(12, 41))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((base > 0).astype(np.uint8), connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    drop = rng.uniform(0.0, 0.4)
    survivors = np.flatnonzero(keep)
    keep[survivors[rng.random(len(survivors)) < drop]] = False
    lines = (keep[labels] * 255).astype(np.uint8)
    thicken = int(rng.integers(1, 4))
    lines = cv2.dilate(lines, np.ones((thicken + 1, thicken + 1), np.uint8))
    height, width = lines.shape
    jitter = rng.uniform(-0.005, 0.005, size=(2, 2))
    shift = rng.uniform(-0.005, 0.005, size=2) * np.array([width, height])
    matrix = np.eye(2) + jitter
    center = np.array([width / 2, height / 2])
    affine = np.hstack([matrix, (center - matrix @ center + shift)[:, None]]).astype(np.float32)
    lines = cv2.warpAffine(lines, affine, (width, height), flags=cv2.INTER_LINEAR, borderValue=0)
    lines = np.where(lines > 127, 255, 0).astype(np.uint8)
    return lines, {"type": "sketch", "base": info, "min_area": min_area, "drop": round(float(drop), 3),
                   "thicken": thicken, "affine": affine.round(4).tolist()}


def make_condition(gray, seed, kind=None):
    rng = np.random.default_rng(seed)
    if kind is None:
        kind = rng.choice(list(TYPE_WEIGHTS), p=list(TYPE_WEIGHTS.values()))
    if kind == "canny":
        return canny(gray, rng)
    if kind == "xdog":
        return xdog(gray, rng)
    return sketch(gray, rng)


def sketch_from_drawing(gray, threshold=128, min_area=6):
    """Dark-on-white hand drawing -> white-on-black lines, as used by kaist_style_generator.py --sketch."""
    inverted = 255 - gray
    lines = np.where(inverted >= threshold, 255, 0).astype(np.uint8)
    return remove_small(lines, min_area)


def thin(binary):
    """Zhang-Suen thinning of a 0/255 or bool image (numpy only)."""
    image = (np.asarray(binary) > 0).astype(np.uint8)
    image = np.pad(image, 1)
    while True:
        changed = False
        for step in (0, 1):
            p = image
            n = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
            center = p[1:-1, 1:-1]
            b = sum(x.astype(np.int16) for x in n)
            seq = n + [n[0]]
            a = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.int16) for i in range(8))
            if step == 0:
                c1 = n[0] * n[2] * n[4]
                c2 = n[2] * n[4] * n[6]
            else:
                c1 = n[0] * n[2] * n[6]
                c2 = n[0] * n[4] * n[6]
            remove = (center == 1) & (b >= 2) & (b <= 6) & (a == 1) & (c1 == 0) & (c2 == 0)
            if remove.any():
                changed = True
                image[1:-1, 1:-1][remove] = 0
        if not changed:
            return image[1:-1, 1:-1].astype(bool)
