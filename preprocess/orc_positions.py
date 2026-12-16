#!/usr/bin/env python3
"""
Position of every Oxford RobotCar frame from the RTK ground truth of the dataset. Frame i (image {i:06d}.png) of a
traverse is the image of the original dataset named in dataset_files/ORC/<traverse>_timestamps.csv, so its position
and heading are read from the traverse's RTK log (dataset_files/ORC/<traverse>_rtk.csv) at that timestamp.

Writes dataset_files/orc_positions.npz with, per traverse T (Sun, Dusk, Rain):
  T_rtk_xy   (3876, 2) (northing, easting) in metres (UTM 30U)
  T_heading  (3876,)   yaw, rad
  T_stamps   (3876,)   image timestamp, us
  T_outside  (3876,)   whether the timestamp lies outside the RTK log
Frames outside the RTK log take the pose between their neighbouring frames: Rain 0-4 (2 s before the log starts,
while parked), Dusk 3875 (2 ms after it ends) and Sun 2762-2766 (saturated images in sun glare stamped with the
route start). map_density.route smooths the track over a few frames.

    pixi run python preprocess/orc_positions.py
"""
import numpy as np

from map_density.config import DATASET_FILES, DATASETS
from map_density.route import ORC_POSITIONS

ORC_DIR = DATASET_FILES / "ORC"
TRAVERSES = ("Sun", "Dusk", "Rain")


def read_csv(path):
    """{column: (rows,) str array} of a CSV file."""
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    names = lines[0].split(",")
    rows = np.array([line.split(",") for line in lines[1:]])
    return {name: rows[:, i] for i, name in enumerate(names)}


def image_stamps(traverse, num_frames):
    """(num_frames,) timestamp (us) of the original image of each frame."""
    names = read_csv(ORC_DIR / f"{traverse}_timestamps.csv")["Image from ORC"][:num_frames]
    return np.array([name.removesuffix(".png") for name in names], dtype=np.int64)


def rtk_poses(rtk_csv, stamps):
    """(northing, easting), heading and whether each of `stamps` lies outside the RTK log; frames outside take the pose
    between their neighbouring frames (by index)."""
    rtk = read_csv(rtk_csv)
    t = rtk["timestamp"].astype(np.int64)
    outside = (stamps < t[0]) | (stamps > t[-1])
    pose = np.column_stack([np.interp(stamps, t, rtk["northing"].astype(float)),
                            np.interp(stamps, t, rtk["easting"].astype(float)),
                            np.interp(stamps, t, np.unwrap(rtk["yaw"].astype(float)))])
    index = np.arange(len(stamps))
    for c in range(3):
        pose[outside, c] = np.interp(index[outside], index[~outside], pose[~outside, c])
    return pose[:, :2], pose[:, 2], outside


def main():
    num_frames = DATASETS["ORC"]["num_frames"]
    out = dict(np.load(ORC_POSITIONS)) if ORC_POSITIONS.exists() else {}   # keeps other traverses (e.g. Overcast)
    for traverse in TRAVERSES:
        stamps = image_stamps(traverse, num_frames)
        xy, heading, outside = rtk_poses(ORC_DIR / f"{traverse}_rtk.csv", stamps)
        out.update({f"{traverse}_rtk_xy": xy, f"{traverse}_heading": heading, f"{traverse}_stamps": stamps,
                    f"{traverse}_outside": outside})
        print(f"{traverse}: {num_frames} frames, {int(outside.sum())} outside the RTK log")
    np.savez(ORC_POSITIONS, **out)
    print(f"Saved {ORC_POSITIONS}")


if __name__ == "__main__":
    main()
