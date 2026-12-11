"""
Rebuild trajectory_points_no_scale_alternative.csv: a smooth, starboard-keeping path
from the harbor along the Western Scheldt 250cm contour to the east map end.

The first N_FIXED points are copied from trajectory_points_no_scale.csv (shared
harbor exit). The rest is an elastic band: pulled
to starboard of the channel center, smoothed, kept CLEARANCE from the banks where the
channel allows it and smoothed further where its bend radius drops below R_MIN.
Clearance has priority over the radius.

Usage:
    python build_alternative_trajectory.py [env_dir] [output_csv]
    env_dir defaults to fw/environments; output_csv to the alternative trajectory file there.
"""

import os
import sys
import shapely
import numpy as np

from scipy import ndimage

CLEARANCE = 110.0        # m, minimum bank clearance where possible (one ship length)
KEEP_STARBOARD = 0.4     # starboard offset as a fraction of the local half-width
R_MIN = 700.0            # m, radius target (original trajectory beyond the harbor: >= 741 m)
R_PASSES = 32            # radius-smoothing passes per iteration (vs. starboard attraction)
N_FIXED = 10             # leading points shared with trajectory_points_no_scale.csv
BAND_DS = 20.0           # m, working resolution of the band
ITERATIONS = 1500
SEARCH = 350.0           # m, half-window of the center search along the normal
END_MARGIN = 250.0       # m, stop this far before the east map cut-off
SEG_TURN_DEG = 3.5       # output spacing: about this heading change per segment
SEG_MIN, SEG_MAX = 50.0, 350.0   # m, output segment length bounds (350 = CHECKPOINTS_DISTANCE)

# Raster of the 250cm contour.
RES = 5.0
X0, X1, Y0, Y1 = 1700.0, 8300.0, -5700.0, 1900.0
CUTOFF_X = 7985.0        # east map cut-off (MAP_CUTOFF_LINES in py_sim_env.py), not a real bank
CUTOFF_Y = (-5330.0, -4630.0)

# Rough route after the shared start (trajectory_points_no_scale_alternative_old.csv,
# thinned, plus the extension to the east end). The band moves it into place.
GUIDE = np.array([
    (3228, 1244), (3729, 1304), (4357, 1023), (5030, 681), (5765, 338), (6312, 100),
    (6589, -302), (6652, -593), (6594, -841), (6434, -1267), (6094, -1713), (5633, -2319),
    (5560, -2550), (5420, -2950), (5380, -3350), (5500, -3750), (5800, -4020),
    (6250, -4200), (6750, -4330), (7250, -4520), (7650, -4800), (CUTOFF_X - 40, -4980),
], dtype=float)


def load_xy(path):
    """
    (N, 2) x, y array from a CSV with one header row.
    """

    return np.loadtxt(path, delimiter=',', skiprows=1)


class ClearanceField:
    """
    Distance [m] to the nearest real bank on a raster of the 250cm contour.
    """

    def __init__(self, contour):
        """
        Rasterize the water inside `contour` (x, y points) and its distance and gradient fields.
        """

        poly = shapely.make_valid(shapely.Polygon(contour))
        self.xs = np.arange(X0, X1, RES)
        self.ys = np.arange(Y0, Y1, RES)
        xx, yy = np.meshgrid(self.xs, self.ys)
        water = shapely.contains_xy(poly, xx.ravel(), yy.ravel()).reshape(xx.shape)
        # Water beyond the map cut-off, so the cut-off edge does not count as a bank.
        water |= (xx > CUTOFF_X) & (yy > CUTOFF_Y[0]) & (yy < CUTOFF_Y[1])
        self.dist = ndimage.distance_transform_edt(water) * RES
        gy, gx = np.gradient(self.dist)
        norm = np.hypot(gx, gy) + 1e-9
        self.gx, self.gy = gx / norm, gy / norm
        self.poly = poly

    def _sample(self, grid, p):
        """
        Nearest raster value of `grid` at the points `p` (N x 2, or one point).
        """

        p = np.atleast_2d(p)
        i = np.clip(np.round((p[:, 1] - self.ys[0]) / RES).astype(int), 0, len(self.ys) - 1)
        j = np.clip(np.round((p[:, 0] - self.xs[0]) / RES).astype(int), 0, len(self.xs) - 1)
        return grid[i, j]

    def clearance(self, p):
        """
        Distance [m] to the nearest bank at the points `p`.
        """

        return self._sample(self.dist, p)

    def gradient(self, p):
        """
        Unit gradient of the clearance at the points `p` (direction away from the bank).
        """

        return np.c_[self._sample(self.gx, p), self._sample(self.gy, p)]


def resample(p, ds):
    """
    Points evenly spaced (about ds) along polyline p, end points included.
    """

    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(2, int(round(s[-1] / ds)) + 1)
    si = np.linspace(0.0, s[-1], n)
    return np.c_[np.interp(si, s, p[:, 0]), np.interp(si, s, p[:, 1])]


def bend_radius(p, k=3):
    """
    Bend radius [m] per point from the circle through p[i-k], p[i], p[i+k] (inf at the ends).
    """

    r = np.full(len(p), np.inf)
    a_, b_, c_ = p[:-2 * k], p[k:-k], p[2 * k:]
    la = np.linalg.norm(b_ - c_, axis=1)
    lb = np.linalg.norm(a_ - c_, axis=1)
    lc = np.linalg.norm(a_ - b_, axis=1)
    cross = np.abs((b_ - a_)[:, 0] * (c_ - a_)[:, 1] - (b_ - a_)[:, 1] * (c_ - a_)[:, 0])
    r[k:-k] = np.where(cross > 1e-9, la * lb * lc / (2.0 * cross + 1e-12), np.inf)
    return r


def starboard_targets(field, p):
    """
    Channel center along each point's normal, shifted to starboard by
    min(KEEP_STARBOARD * half-width, half-width - CLEARANCE), never to port.
    """

    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    stbd = np.c_[t[:, 1], -t[:, 0]]
    offsets = np.arange(-SEARCH, SEARCH + 1.0, RES)
    mid = len(offsets) // 2
    targets = p.copy()
    for i in range(len(p)):
        line = p[i] + offsets[:, None] * stbd[i]
        d = field.clearance(line)
        # Only the water connected to p[i] along the normal.
        lo = mid
        while lo > 0 and d[lo - 1] > 0:
            lo -= 1
        hi = mid
        while hi < len(offsets) - 1 and d[hi + 1] > 0:
            hi += 1
        j = lo + int(np.argmax(d[lo:hi + 1]))
        half_width = d[j]
        shift = max(0.0, min(KEEP_STARBOARD * half_width, half_width - CLEARANCE))
        targets[i] = line[j] + shift * stbd[i]
    return targets


def push_from_banks(field, p, gain=2.0):
    """
    Move points closer than CLEARANCE to a bank up the clearance gradient, spread
    along the path (sigma about 200 m) so a bank tip bends the path smoothly.
    """

    deficit = np.clip(CLEARANCE - field.clearance(p), 0.0, None)
    disp = ndimage.gaussian_filter1d(deficit[:, None] * field.gradient(p), sigma=10, axis=0, mode='nearest')
    return p + gain * disp


def smooth(entry, free, weight=None, passes=1):
    """
    Laplacian smoothing of `free`, with the two `entry` points fixed in front of it.
    """

    w = np.ones(len(free)) if weight is None else weight
    for _ in range(passes):
        band = np.vstack([entry, free])
        lap = band[:-2] + band[2:] - 2.0 * band[1:-1]
        free[:-1] += 0.25 * w[:-1, None] * lap[1:]
    return free


def build_band(field, fixed, guide):
    """
    Optimized band (BAND_DS spacing) continuing from fixed[-1], ending before the east cut-off.
    """

    entry = fixed[-2:]
    free = resample(np.vstack([fixed[-1:], guide]), BAND_DS)[1:]
    targets = np.empty((0, 2))
    for it in range(ITERATIONS):
        if it % 5 == 0 or len(targets) != len(free):
            targets = starboard_targets(field, np.vstack([entry, free]))[2:]
        free += 0.05 * (targets - free)
        free = smooth(entry, free, passes=4)
        r = bend_radius(np.vstack([entry, free]))[2:]
        w = np.convolve((r < R_MIN).astype(float), np.ones(15), 'same').clip(0.0, 1.0)
        free = smooth(entry, free, weight=w, passes=R_PASSES)
        free = push_from_banks(field, free)
        if it % 10 == 9:
            free = resample(np.vstack([fixed[-1:], free]), BAND_DS)[1:]
    free = resample(np.vstack([fixed[-1:], free]), BAND_DS)[1:]
    beyond = np.flatnonzero(free[:, 0] >= CUTOFF_X - END_MARGIN)
    return free[:beyond[0]] if len(beyond) else free


def to_waypoints(start, band):
    """
    Thin the band to waypoints: about SEG_TURN_DEG heading change per segment,
    segment length within [SEG_MIN, SEG_MAX]. The last band point is kept.
    """

    p = np.vstack([start, band])
    seg = np.clip(bend_radius(p) * np.radians(SEG_TURN_DEG), SEG_MIN, SEG_MAX)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    out, last = [], 0.0
    for i in range(1, len(p)):
        if s[i] - last >= seg[i] or i == len(p) - 1:
            out.append(p[i])
            last = s[i]
    return np.array(out)


def main():
    """
    Build the alternative trajectory from the main one and write it to CSV
    (args: environment folder, output CSV).
    """

    env_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join("fw", "environments")
    out_csv = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        env_dir, "trajectory_points_no_scale_alternative.csv")

    main_path = load_xy(os.path.join(env_dir, "trajectory_points_no_scale.csv"))
    field = ClearanceField(load_xy(os.path.join(env_dir, "env_Sche_250cm_no_scale.csv")))

    fixed = main_path[:N_FIXED]
    guide = GUIDE
    if not (field.clearance(guide) > 0).all():
        raise ValueError("A guide point lies outside the 250cm contour.")

    band = build_band(field, fixed, guide)
    path = np.vstack([fixed, to_waypoints(fixed[-1], band)])
    np.savetxt(out_csv, path, delimiter=',', header='x,y', comments='', fmt='%.15g')
    print(f"{len(path)} points, {np.linalg.norm(np.diff(path, axis=0), axis=1).sum():.0f} m, written to {out_csv}")


if __name__ == "__main__":
    main()
