"""Bidding-zone shapes and the weather-grid mask for the 10 zones.

Shapes come from the GeoJSON files bundled with entsoe-py (MIT, version pinned in uv.lock):
  - single-zone countries (AT, CZ, DE-LU, FR, HU, NL, PL): Natural Earth admin-0, public domain
  - NO2: NVE (Norwegian Water Resources and Energy Directorate), NLOD 2.0, credit NVE
  - SE3, SE4: redrawn by the entsoe-py authors from Svenska kraftnat's zone map
Land polygons only: offshore grid points are not in any zone.

Writes
  data/zones/zones.geojson       the 10 shapes as used
  data/zones/grid_mask.parquet   (zone, lat, lon) of every ECMWF 0.25 deg grid point inside a zone

Run: uv run python -m eu_power_desk.zones
"""

from __future__ import annotations

import json
from pathlib import Path

import entsoe
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import mapping, shape

from .common import DATA, setup_logging, write_bytes_atomic, write_parquet

GEOJSON_DIR = Path(entsoe.__file__).parent / "geo" / "geojson"
FILES = {
    "DE-LU": "DE_LU", "FR": "FR", "NL": "NL", "AT": "AT", "PL": "PL",
    "CZ": "CZ", "HU": "HU", "SE3": "SE_3", "SE4": "SE_4", "NO2": "NO_2",
}
# Same grid as the ECMWF crop in ecmwf.py: 41..64 N, -6..25 E, 0.25 deg (93 x 125).
LATS = np.round(np.arange(64.0, 40.999, -0.25), 2)
LONS = np.round(np.arange(-6.0, 25.001, 0.25), 2)
OUT = DATA / "zones"


def load_shape(zone: str) -> shapely.Geometry:
    data = json.loads((GEOJSON_DIR / f"{FILES[zone]}.geojson").read_text(encoding="utf-8"))
    geom = shapely.union_all([shape(f["geometry"]) for f in data["features"]])
    return shapely.make_valid(geom)


def grid_mask(shapes: dict[str, shapely.Geometry]) -> pd.DataFrame:
    lat_g, lon_g = np.meshgrid(LATS, LONS, indexing="ij")
    rows = []
    for zone, geom in shapes.items():
        inside = shapely.contains_xy(geom, lon_g, lat_g)
        rows.append(pd.DataFrame({"zone": zone, "lat": lat_g[inside], "lon": lon_g[inside]}))
    return pd.concat(rows, ignore_index=True).astype({"lat": "float32", "lon": "float32"})


def main() -> None:
    log = setup_logging("zones")
    shapes = {zone: load_shape(zone) for zone in FILES}
    fc = {"type": "FeatureCollection",
          "features": [{"type": "Feature", "properties": {"zone": z}, "geometry": mapping(g)} for z, g in shapes.items()]}
    write_bytes_atomic(OUT / "zones.geojson", json.dumps(fc).encode("utf-8"))
    mask = grid_mask(shapes)
    write_parquet(mask, OUT / "grid_mask.parquet")
    box = shapely.box(LONS.min(), LATS.min(), LONS.max(), LATS.max())
    for zone, geom in shapes.items():
        parts = [p for p in getattr(geom, "geoms", [geom]) if p.intersects(box)]
        outside = geom.difference(box).area / geom.area if geom.area else 0
        log.info("REPORT %-5s grid points %4d | land parts inside the grid box %d | share of shape outside the box %.1f%%",
                 zone, int((mask["zone"] == zone).sum()), len(parts), 100 * outside)
    dup = mask.duplicated(["lat", "lon"], keep=False)
    log.info("REPORT grid points in more than one zone: %d", int(dup.sum()))
    log.info("REPORT source: entsoe-py %s geojson", entsoe.__version__)


if __name__ == "__main__":
    main()
