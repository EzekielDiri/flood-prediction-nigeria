"""Pull the flood records around Nigeria out of the global Groundsource file."""
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Data" / "groundsource_download" / "groundsource.parquet"
OUT = ROOT / "Data" / "floods_nigeria_region.csv"

# Bounding box that contains Nigeria (degrees)
LON_MIN, LON_MAX, LAT_MIN, LAT_MAX = 2.5, 14.8, 4.0, 14.0


def exterior_rings(wkb, offset=0):
    """Return the outer rings of a WKB polygon or multipolygon and the end offset."""
    order = "<" if wkb[offset] == 1 else ">"
    kind = struct.unpack_from(order + "I", wkb, offset + 1)[0]
    offset += 5
    count = struct.unpack_from(order + "I", wkb, offset)[0]
    offset += 4
    rings = []
    if kind == 3:
        for i in range(count):
            n = struct.unpack_from(order + "I", wkb, offset)[0]
            offset += 4
            if i == 0:
                pts = np.frombuffer(wkb, dtype=order + "f8", count=2 * n, offset=offset)
                rings.append(pts.reshape(n, 2))
            offset += 16 * n
    elif kind == 6:
        for _ in range(count):
            sub, offset = exterior_rings(wkb, offset)
            rings.extend(sub)
    else:
        raise ValueError(f"unexpected geometry type {kind}")
    return rings, offset


def centre(wkb):
    """Area-weighted centroid of the outer rings (planar, adequate for small areas)."""
    rings, _ = exterior_rings(wkb)
    total, cx, cy = 0.0, 0.0, 0.0
    for r in rings:
        x, y = r[:, 0] - r[0, 0], r[:, 1] - r[0, 1]
        cross = x[:-1] * y[1:] - x[1:] * y[:-1]
        area = cross.sum() / 2
        if abs(area) < 1e-12:
            continue
        gx = ((x[:-1] + x[1:]) * cross).sum() / (6 * area) + r[0, 0]
        gy = ((y[:-1] + y[1:]) * cross).sum() / (6 * area) + r[0, 1]
        total += abs(area)
        cx += gx * abs(area)
        cy += gy * abs(area)
    if total == 0:
        pts = np.vstack(rings)
        return pts[:, 0].mean(), pts[:, 1].mean()
    return cx / total, cy / total


def main():
    kept, seen = [], 0
    for batch in pq.ParquetFile(SOURCE).iter_batches(batch_size=50_000):
        df = batch.to_pandas()
        seen += len(df)
        xy = np.array([centre(bytes(g)) for g in df["geometry"]])
        df["lon"], df["lat"] = xy[:, 0], xy[:, 1]
        inside = df["lon"].between(LON_MIN, LON_MAX) & df["lat"].between(LAT_MIN, LAT_MAX)
        kept.append(df.loc[inside].drop(columns="geometry"))
    out = pd.concat(kept, ignore_index=True).sort_values(["flood_start_date", "uuid"])
    out.to_csv(OUT, index=False)
    print(f"records in global file: {seen:,}")
    print(f"records in the Nigeria bounding box: {len(out):,}")


if __name__ == "__main__":
    main()
