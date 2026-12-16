#!/usr/bin/env python3
"""
Position of every Nordland frame (all 35,768 images of each traverse) from the GPS logs of the dataset,
dataset_files/nordland/<traverse>.csv. Writes dataset_files/nordland_positions.npy: (35768, 2) (northing, easting) in
metres (UTM zone 33N, WGS84); row k is images-{k+1:05d}.png of every traverse. The pipeline uses the 33,151 frames
outside tunnels (map_density.route.nordland_frames).

Units of the logs: lat/lon are degrees x 1e5, tid a clock time H MM SS cc.

How frames are placed:
  - The four Nordland videos are synchronised to summer: frame k shows the same place in every traverse (the best
    MegaLoc match of frame k of another traverse is frame k, median offset 0 along the whole route). The summer video
    runs in real time at 1 frame/s, so frame k was taken at summer GPS time FRAME0_TIME + k seconds, and every
    traverse gets the summer position of that time.
  - FRAME0_TIME: frame 168 is at 5:38:06 (the Nordland matching of Patch-NetVLAD); matching the stops in the summer
    video (frames that stop changing) with those in the summer GPS moves this 5 s earlier along the whole route.
  - The logs are cleaned: rows with corrupt or repeated times are dropped, and so are fixes more than OUTLIER_M from
    the tracks of all other traverses or, next to a GPS gap, faster than MAX_SPEED_MS from their neighbour. The
    summer log is cut at its arrival in Bodo (SUMMER_END_TIME); later rows are not in the video.
  - Positions between GPS fixes are interpolated in time. Over GPS gaps (tunnels, a 12 min outage) the track of the
    traverse with the densest fixes there is used, so frames follow the line instead of the chord.
  - Frames before the first / after the last summer fix (train standing in Trondheim / Bodo) take that fix.

    pixi run python preprocess/nordland_positions.py
"""
import numpy as np
from scipy.spatial import cKDTree

from map_density.config import DATASET_FILES
from map_density.route import NORDLAND_NUM_IMAGES, NORDLAND_POSITIONS

TRAVERSES = ("fall", "spring", "summer", "winter")
GPS_DIR = DATASET_FILES / "nordland"
REFERENCE = "summer"            # the traverse the videos are synchronised to
FRAME0_TIME = "5:35:13"         # summer GPS time of frame 0 (5:38:06 - 168 s - 5 s, see above)
SUMMER_END_TIME = "15:29:04"    # last summer fix in the video (arrival in Bodo)
GAP_S = 10                      # GPS gaps longer than this are filled with another traverse's track
OUTLIER_M = 100                 # fixes further than this from every other traverse's track are dropped
MAX_SPEED_MS = 45               # 162 km/h; the line allows 130 km/h


def load_log(traverse):
    """(t seconds, lat, lon) of a traverse's GPS log, strictly increasing in time, in CSV units."""
    text = (GPS_DIR / f"{traverse}.csv").read_text().replace("\r", "\n")   # the CSVs use \r line ends
    lines = [line for line in text.split("\n") if line.strip()]
    columns = lines[0].split(",")
    values = np.array([[float(v) if v else np.nan for v in line.split(",")] for line in lines[1:]])
    tid, lat, lon = (values[:, columns.index(name)] for name in ("tid", "lat", "lon"))
    ok = tid % 100 == 0                    # corrupt rows, e.g. tid 4401 or 322 in the middle of the day
    t, lat, lon = tid_to_seconds(tid[ok].astype(np.int64)), lat[ok], lon[ok]
    increasing = t > np.maximum.accumulate(np.r_[-1, t[:-1]])   # drops repeated and out-of-order times
    t, lat, lon = t[increasing], lat[increasing], lon[increasing]
    if traverse == REFERENCE:
        keep = t <= clock_to_seconds(SUMMER_END_TIME)
        t, lat, lon = t[keep], lat[keep], lon[keep]
    return t, lat, lon


def tid_to_seconds(tid):
    """CSV time stamps are clock times written as H MM SS cc (e.g. 5380600 = 5:38:06.00)."""
    tid = np.asarray(tid, dtype=np.int64) // 100
    return (tid // 10000) * 3600 + (tid // 100 % 100) * 60 + tid % 100


def clock_to_seconds(clock):
    h, m, s = map(int, clock.split(":"))
    return h * 3600 + m * 60 + s


def haversine_m(lat1, lon1, lat2, lon2):
    """Distance in metres between points given in degrees."""
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371000 * np.arcsin(np.sqrt(a))


def utm33(lat, lon):
    """
    (northing, easting) in metres of positions in degrees: UTM zone 33N on the WGS84 ellipsoid (EPSG:32633,
    central meridian 15 E, the zone Norway maps in), by the Krueger series to third order in n (sub-mm here).
    """
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    n = f / (2 - f)
    big_a = a / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64)
    alpha = (n / 2 - 2 * n ** 2 / 3 + 5 * n ** 3 / 16, 13 * n ** 2 / 48 - 3 * n ** 3 / 5, 61 * n ** 3 / 240)
    phi, dlam = np.radians(lat), np.radians(lon - 15.0)
    e2n = 2 * np.sqrt(n) / (1 + n)
    t = np.sinh(np.arctanh(np.sin(phi)) - e2n * np.arctanh(e2n * np.sin(phi)))
    xi, eta = np.arctan2(t, np.cos(dlam)), np.arctanh(np.sin(dlam) / np.sqrt(1 + t ** 2))
    northing = xi + sum(al * np.cos(2 * j * eta) * np.sin(2 * j * xi) for j, al in enumerate(alpha, 1))
    easting = eta + sum(al * np.sin(2 * j * eta) * np.cos(2 * j * xi) for j, al in enumerate(alpha, 1))
    return k0 * big_a * northing, 500000.0 + k0 * big_a * easting


def planar_m(lat, lon):
    """Local planar coordinates (metres) of CSV positions, for nearest-point searches."""
    lat_rad, lon_rad = np.radians(lat / 1e5), np.radians(lon / 1e5)
    return np.column_stack([6371000 * lat_rad, 6371000 * lon_rad * np.cos(lat_rad)])


def drop_outliers(logs):
    """
    Drops the fixes more than OUTLIER_M from the tracks of all other traverses (e.g. the first fix after a
    tunnel, often hundreds of metres off the line). The tracks are interpolated at 0.2 s to measure this.
    """
    trees = {}
    for name, (t, lat, lon) in logs.items():
        dense_t = np.arange(t[0], t[-1], 0.2)
        trees[name] = cKDTree(planar_m(np.interp(dense_t, t, lat), np.interp(dense_t, t, lon)))
    cleaned = {}
    for name, (t, lat, lon) in logs.items():
        xy = planar_m(lat, lon)
        off_line = np.min([tree.query(xy)[0] for other, tree in trees.items() if other != name], axis=0)
        keep = off_line <= OUTLIER_M
        t, lat, lon = t[keep], lat[keep], lon[keep]
        num_off_line = np.sum(~keep)
        # fixes next to a GPS gap that are too far from their neighbour 1 s away (off along the line)
        while True:
            dt = np.diff(t)
            too_fast = haversine_m(lat[:-1] / 1e5, lon[:-1] / 1e5, lat[1:] / 1e5, lon[1:] / 1e5) > MAX_SPEED_MS * dt
            after_gap = np.where(too_fast & (dt == 1) & (np.r_[0, dt[:-1]] > 1))[0]          # drop fix i
            before_gap = np.where(too_fast & (dt == 1) & (np.r_[dt[1:], 0] > 1))[0] + 1      # drop fix i + 1
            bad = np.union1d(after_gap, before_gap)
            if len(bad) == 0:
                break
            keep = np.ones(len(t), bool)
            keep[bad] = False
            t, lat, lon = t[keep], lat[keep], lon[keep]
        cleaned[name] = (t, lat, lon)
        print(f"  {name}: dropped {num_off_line} fixes more than {OUTLIER_M} m from the other tracks and "
              f"{len(logs[name][0]) - num_off_line - len(t)} next to gaps, of {len(logs[name][0])}")
    return cleaned


def nearest_index(lat, lon, p_lat, p_lon):
    return int(np.argmin(haversine_m(lat / 1e5, lon / 1e5, p_lat / 1e5, p_lon / 1e5)))


def fill_gap(t_a, t_b, p_a, p_b, logs, skip):
    """
    Positions at t_a+1 .. t_b-1 seconds between the fixes p_a (at t_a) and p_b (at t_b), following the track
    of the traverse whose log has the shortest gap between the points nearest to p_a and p_b. That track is
    walked at its own speed, rescaled to the length of the gap, and shifted to start at p_a and end at p_b.
    Returns None if no traverse has a shorter gap there.
    """
    best = None
    for name, (t, lat, lon) in logs.items():
        if name == skip:
            continue
        i, j = nearest_index(lat, lon, *p_a), nearest_index(lat, lon, *p_b)
        if j <= i:
            continue
        max_gap = np.max(np.diff(t[i:j + 1]))
        if max_gap < t_b - t_a and (best is None or max_gap < best[0]):
            best = (max_gap, name, i, j)
    if best is None:
        return None
    _, name, i, j = best
    t, lat, lon = logs[name]
    s = np.arange(t_a + 1, t_b) - t_a
    tau = t[i] + s / (t_b - t_a) * (t[j] - t[i])
    w = s / (t_b - t_a)
    fill_lat = np.interp(tau, t, lat) + (1 - w) * (p_a[0] - lat[i]) + w * (p_b[0] - lat[j])
    fill_lon = np.interp(tau, t, lon) + (1 - w) * (p_a[1] - lon[i]) + w * (p_b[1] - lon[j])
    return name, fill_lat, fill_lon


def reference_track(logs):
    """1 Hz (t, lat, lon) of the reference log, with its gaps filled (see fill_gap)."""
    t, lat, lon = logs[REFERENCE]
    grid = np.arange(t[0], t[-1] + 1)
    grid_lat, grid_lon = np.interp(grid, t, lat), np.interp(grid, t, lon)
    for a in np.where(np.diff(t) > GAP_S)[0]:
        filled = fill_gap(t[a], t[a + 1], (lat[a], lon[a]), (lat[a + 1], lon[a + 1]), logs, skip=REFERENCE)
        if filled is None:
            continue
        name, fill_lat, fill_lon = filled
        rows = slice(t[a] + 1 - grid[0], t[a + 1] - grid[0])
        moved = haversine_m(grid_lat[rows] / 1e5, grid_lon[rows] / 1e5, fill_lat / 1e5, fill_lon / 1e5)
        grid_lat[rows], grid_lon[rows] = fill_lat, fill_lon
        print(f"  gap {t[a + 1] - t[a]:4d} s after {t[a] // 3600}:{t[a] // 60 % 60:02d}:{t[a] % 60:02d} "
              f"filled from {name}: up to {moved.max():.0f} m from the chord")
    return grid, grid_lat, grid_lon


def main():
    print("Cleaning the GPS logs:")
    logs = drop_outliers({name: load_log(name) for name in TRAVERSES})
    print(f"Filling the {REFERENCE} GPS gaps longer than {GAP_S} s:")
    grid, grid_lat, grid_lon = reference_track(logs)
    frame_t = clock_to_seconds(FRAME0_TIME) + np.arange(NORDLAND_NUM_IMAGES)
    lat, lon = np.interp(frame_t, grid, grid_lat), np.interp(frame_t, grid, grid_lon)
    northing, easting = utm33(lat / 1e5, lon / 1e5)
    step_m = np.hypot(np.diff(northing), np.diff(easting))
    print(f"{NORDLAND_NUM_IMAGES} frames, route {step_m.sum() / 1000:.1f} km, frame spacing: median "
          f"{np.median(step_m):.1f} m, max {step_m.max():.1f} m")
    np.save(NORDLAND_POSITIONS, np.column_stack([northing, easting]))
    print(f"Saved {NORDLAND_POSITIONS}")


if __name__ == "__main__":
    main()
