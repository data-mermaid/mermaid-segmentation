#!/usr/bin/env python3
"""MEOW realm (Spalding et al. 2007) of each CoralNet source, from its scraped coordinates.

A coordinate is assigned the realm of the MEOW ecoregion it falls in (the "NoCoast" layer, as in
``inat/iNat_Genus_Realm_Presence.ipynb``), else of the nearest ecoregion within ``--snap-km`` (geodesic). The snap is
wide because many source coordinates are rounded or placed on land. Realms of the coordinate with its longitude /
latitude sign flipped are written too, to spot sign errors.

Conservative: a source gets a realm only from its coordinates or from a place named in its own name or description,
never from its affiliation alone. ``OVERRIDES`` holds hand assignments that win over the coordinates, each backed by
a place in the name or description (wrong-sign coordinates are only corrected when that text confirms the place).
``NO_REALM`` drops the coordinate realm of sources whose coordinates are placeholders. Sources without coordinates
and without such text get no realm (they still count in "All test data").

Writes one row per source: ``source_id``, ``name``, ``latitude``, ``longitude``, ``realm_coord``, ``dist_km`` (0 when
inside a polygon), ``realm_flip_lon``, ``realm_flip_lat``, ``realm`` (the one to use), ``realm_source``
(``override`` / ``coordinates`` / ``none``) and ``reason`` (for ``override`` and ``NO_REALM``).

Usage (from the repository root):
    python experiments/coral_cover/assign_regions.py \
        --sources-csv experiments/coral_cover/outputs/eligibility_test_final_resmixed.csv \
        --out experiments/coral_cover/outputs/source_regions.csv
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import geopandas as gpd
import pandas as pd
from pyproj import Geod
from shapely.ops import nearest_points

_REPO_ROOT = Path(__file__).resolve().parents[2]

# source_id -> (realm, reason). Applied after the coordinates. Only where the source's own name or description names
# the place; not from the affiliation alone (wrong-sign coordinates with only an affiliation, e.g. 3768 / 4862
# STENAPA, 4476 Malāma Pūpūkea-Waimea, 6693 / 6551 UH, get no realm).
OVERRIDES = {
    2655: ("Temperate Australasia", "placeholder coordinates; description: Batemans Bay, Sydney, Coffs Harbour (NSW)"),
    6702: ("Tropical Atlantic", "placeholder coordinates; description: 'Monitoreo arrecifal SAV' (Sistema Arrecifal "
                                "Veracruzano)"),
    # Veracruz Reef System: longitude +96 instead of −96; names are its reefs (Chopas, Sacrificios, Santiaguillo,
    # Arrecife Verde), all Universidad Veracruzana
    **{s: ("Tropical Atlantic", "longitude has the wrong sign; name: a reef of the Veracruz Reef System")
       for s in (4982, 5005, 5023, 5024, 5026, 5027, 5100, 5101, 5102, 5130, 5131, 5132, 5436, 5437, 5438, 5439,
                 5440, 5441, 5492, 5493, 5494, 5495, 5496, 5497, 6369, 6370, 6371, 7077, 7078, 7079, 7080, 7085,
                 7086, 7087, 7088)},
    5331: ("Tropical Atlantic", "longitude has the wrong sign; name / description: Roatán, Honduras"),
    3249: ("Tropical Atlantic", "longitude has the wrong sign; name: Biscayne Bay, Florida"),
    4789: ("Tropical Atlantic", "longitude has the wrong sign; description: Sint Eustatius"),
    5699: ("Tropical Atlantic", "coordinates are in Newfoundland; name: John Pennekamp (Key Largo, Florida)"),
    3406: ("Eastern Indo-Pacific", "longitude has the wrong sign; description: Coconut Island (Kāneʻohe, Oʻahu)"),
    3985: ("Central Indo-Pacific", "latitude has the wrong sign; name: OTI (One Tree Island, as 6673; the flipped "
                                   "coordinates are those of 4767 'One Tree Island')"),
    1826: ("Central Indo-Pacific", "latitude has the wrong sign; name / description: Norfolk Island"),
    3975: ("Western Indo-Pacific", "latitude has the wrong sign; description: Tumbatu Island (Zanzibar)"),
}

# source_id -> reason: coordinates are a placeholder, so their realm is not used.
NO_REALM = {
    2903: "placeholder coordinates (24, 121: centre of Taiwan, on land); description does not name a place",
    6191: "coordinates on land in central Taiwan; description does not name a place",
    6551: "placeholder coordinates (90, 90); only the affiliation (UH Hilo) hints at a place",
    2030: "coordinates on land (Arabian Peninsula); 'Barbers Point' in the name is not enough to correct them",
}


def realms(lon, lat, meow: gpd.GeoDataFrame, max_km: float) -> tuple[list, list]:
    """Realm and geodesic distance (km; 0 inside) of each coordinate; None beyond max_km."""
    geod = Geod(ellps="WGS84")
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs=4326)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # degrees only pick the candidate polygon; the distance is geodesic below
        j = gpd.sjoin_nearest(pts, meow[["REALM", "geometry"]], how="left", max_distance=5.0)
    j = j[~j.index.duplicated()]
    out, dist = [], []
    for pt, ix, realm in zip(j.geometry, j.index_right, j.REALM):
        if pd.isna(ix):
            out.append(None)
            dist.append(None)
            continue
        poly = meow.geometry.iloc[int(ix)]
        if poly.contains(pt):
            out.append(realm)
            dist.append(0.0)
            continue
        q = nearest_points(pt, poly)[1]
        d = geod.inv(pt.x, pt.y, q.x, q.y)[2] / 1000
        out.append(realm if d <= max_km else None)
        dist.append(round(d, 1))
    return out, dist


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources-csv", type=Path, required=True, help="CSV with source_id, name, latitude, longitude")
    p.add_argument("--meow", type=Path,
                   default=_REPO_ROOT / "inat/data/meow/WCMC-036-MEOW-PPOW-2007-2012-NoCoast.shp")
    p.add_argument("--snap-km", type=float, default=100.0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    src = pd.read_csv(args.sources_csv)[["source_id", "name", "latitude", "longitude"]]
    meow = gpd.read_file(args.meow)
    meow = meow[meow.TYPE == "MEOW"].reset_index(drop=True)  # coastal ecoregions only, not the pelagic provinces

    has = src.latitude.notna() & src.longitude.notna()
    c = src[has]
    for col, (sx, sy) in {"realm_coord": (1, 1), "realm_flip_lon": (-1, 1), "realm_flip_lat": (1, -1)}.items():
        r, d = realms(c.longitude * sx, c.latitude * sy, meow, args.snap_km)
        src.loc[has, col] = r
        if col == "realm_coord":
            src.loc[has, "dist_km"] = d
    src["realm"] = src.realm_coord
    src["realm_source"] = src.realm.notna().map({True: "coordinates", False: "none"})
    src["reason"] = None
    for s, reason in NO_REALM.items():
        src.loc[src.source_id == s, ["realm", "realm_source", "reason"]] = [None, "none", reason]
    for s, (realm, reason) in OVERRIDES.items():
        src.loc[src.source_id == s, ["realm", "realm_source", "reason"]] = [realm, "override", reason]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    src.to_csv(args.out, index=False)
    print(f"{len(src)} sources -> {args.out}")
    print(src.realm_source.value_counts().to_string())
    print(src.realm.value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
