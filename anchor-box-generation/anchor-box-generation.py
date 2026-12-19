import math

def generate_anchors(feature_size: int, image_size: float, scales: list[float], aspect_ratios: list[float]) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    stride = image_size / feature_size

    # Half-width / half-height depend only on (scale, ratio): compute once,
    # not once per grid cell. Order is scales outer, ratios inner.
    halves = []
    for s in scales:
        for r in aspect_ratios:
            root = math.sqrt(r)
            halves.append((s * root / 2.0, s / root / 2.0))   # (w/2, h/2)

    # Cell centers depend only on the row or column index.
    centers = [(k + 0.5) * stride for k in range(feature_size)]

    # Row-major over cells (i outer, j inner), then scale, then ratio.
    return [
        [cx - hw, cy - hh, cx + hw, cy + hh]
        for cy in centers
        for cx in centers
        for hw, hh in halves
    ]