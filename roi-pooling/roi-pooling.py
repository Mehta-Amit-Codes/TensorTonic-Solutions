import math

def roi_pool(feature_map: list, rois: list, output_size: int) -> list:
    """
    Returns a list of pooled grids.
    """
    S = output_size
    H = len(feature_map)
    W = len(feature_map[0])
    result = []

    for x1, y1, x2, y2 in rois:
        hr = y2 - y1
        wr = x2 - x1

        # precompute bin boundaries once per region
        rows = []
        for i in range(S):
            hs = y1 + (i * hr) // S
            he = y1 + ((i + 1) * hr) // S
            if he <= hs:
                he = hs + 1
            rows.append((min(hs, H - 1), min(he, H)))  # clamp only guards degenerate regions

        cols = []
        for j in range(S):
            ws = x1 + (j * wr) // S
            we = x1 + ((j + 1) * wr) // S
            if we <= ws:
                we = ws + 1
            cols.append((min(ws, W - 1), min(we, W)))

        grid = []
        for hs, he in rows:
            band = feature_map[hs:he]
            out_row = []
            for ws, we in cols:
                out_row.append(max(max(r[ws:we]) for r in band))
            grid.append(out_row)

        result.append(grid)

    return result