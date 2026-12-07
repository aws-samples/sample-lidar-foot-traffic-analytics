#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Build tracks from per-frame centroids in s3_data streams.
python3 scripts/track_centroids.py
 --input-dir s3_data
  --start-clock "13:00:00" 
  --min-track-frames 0 --max-match-distance 1.1 --time-window 150  --max-gap-seconds 9 --event-death-x 0.8 --coast-velocity-decay 0.7 --near-wall-gap-seconds 15  --make-video  --make-event 

The s3_data files use a `.gz` extension but contain newline-delimited JSON
(one frame per line). Each frame looks like:
    {"timeOfCapture": "2026-06-10T00:20:51.413261Z",
     "centroids": [[1.673, -3.834]]}

`centroids` is a list of [x, y] pairs with NO track id. This script reads every
stream file under --input-dir (recursively), sorts all frames by time, then
runs a lightweight multi-object tracker that assigns track ids by associating
centroids across consecutive frames (greedy nearest-neighbour with a distance
gate and short-gap coasting to survive detection dropouts).

The tracker produces analytics outputs (foot-traffic chart, events plot,
optional videos and diagnostics). `t`, used internally and in any point
listing, is the global frame index (0-based, in time order across all files).
"""
import argparse
import colorsys
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Circle
import numpy as np

# Matches the UTC timestamp embedded in stream filenames, e.g.
# "jetson-iot-data-stream-1-2026-06-10-15-40-14-<uuid>.gz".
FILENAME_TIME_RE = re.compile(r'(\d{4})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})')


_VERBOSE = False


def _progress(msg, done=False):
    """Write an in-place progress line to stderr (shown even when --verbose is
    off, since long phases otherwise look like a hang). No-op when stderr is
    not a terminal."""
    if not sys.stderr.isatty():
        return
    sys.stderr.write('\r' + msg + (' \n' if done else ' '))
    sys.stderr.flush()


def _log(*args, **kwargs):
    """Write status/debug messages to stderr. Suppressed unless --verbose is
    set, so the terminal stays clean by default."""
    if not _VERBOSE:
        return
    sep = kwargs.get('sep', ' ')
    sys.stderr.write(sep.join(str(a) for a in args) + '\n')
    sys.stderr.flush()

# Golden-angle hue step gives consecutive tracks maximally distinct colors.
_GOLDEN_RATIO_CONJUGATE = 0.61803398875


def track_color(index: int):
    """Return a unique, deterministic RGB color for a track index.

    Uses golden-angle spacing in hue so even adjacent indices look very
    different, with small saturation/value cycling to separate colors that
    would otherwise wrap to a similar hue.
    """
    hue = (index * _GOLDEN_RATIO_CONJUGATE) % 1.0
    saturation = 0.65 + 0.30 * ((index % 3) / 2.0)
    value = 0.95 - 0.25 * ((index % 2) / 1.0)
    return colorsys.hsv_to_rgb(hue, saturation, value)


def roi_dwell_seconds(points, args):
    """Total seconds a track spends inside the event ROI box (y within the
    band and 0 <= x < event_x_max). Integrates the inter-frame dt over the
    segments whose starting point is inside the ROI, so excursions outside the
    ROI are not counted. For a track that is entirely inside the ROI this
    equals its full lifetime."""
    total = 0.0
    for (ta, time_a, xa, ya), (tb, time_b, xb, yb) in zip(points, points[1:]):
        if (args.event_y_min < ya < args.event_y_max
                and 0.0 <= xa < args.event_x_max):
            total += time_b - time_a
    return total


def draw_roi(ax, args, label=True):
    """Draw the event region-of-interest box as dashed gray lines:
    near-wall (--event-death-x) and outer (--event-x-max) x bounds, and the
    --event-y-min / --event-y-max y bounds.
    """
    style = dict(color='gray', linestyle='--', linewidth=1.1, alpha=0.7,
                 zorder=4)
    ax.axvline(args.event_death_x,
               label=(f'ROI x={args.event_death_x:g}-{args.event_x_max:g} m, '
                      f'y={args.event_y_min:g}..{args.event_y_max:g} m'
                      if label else None),
               **style)
    ax.axvline(args.event_x_max, **style)
    ax.axhline(args.event_y_min, **style)
    ax.axhline(args.event_y_max, **style)


class KalmanCV:
    """Constant-velocity Kalman filter with state [x, y, vx, vy].

    Used to predict where a track should be at the next frame (for data
    association) and to smooth the reported positions. Time-aware: each
    predict advances the state by the real elapsed dt, so it handles the
    variable ~1 Hz cadence and gaps correctly.
    """

    def __init__(self, x, y, t, meas_std, accel_std):
        self.mean = np.array([x, y, 0.0, 0.0], dtype=np.float64)
        # Position seeded with measurement noise; velocity highly uncertain.
        self.P = np.diag([meas_std ** 2, meas_std ** 2, 25.0, 25.0])
        self.t = t
        self._meas_var = meas_std ** 2
        self._accel_var = accel_std ** 2

    def predict(self, now, velocity_decay=1.0):
        """Advance the state to time `now`; returns predicted (x, y).

        `velocity_decay` (<=1.0) shrinks the velocity per second of elapsed
        time before propagation. Used while a track is coasting so the
        prediction does not run away in a stale heading when the person has
        likely stopped or turned.
        """
        dt = now - self.t
        if dt <= 0.0:
            return self.mean[0], self.mean[1]
        if velocity_decay < 1.0:
            decay = velocity_decay ** dt
            self.mean[2] *= decay
            self.mean[3] *= decay
        F = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        # Discrete white-noise acceleration process covariance.
        q = self._accel_var
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        Q = q * np.array([
            [dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
            [0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
            [dt3 / 2.0, 0.0, dt2, 0.0],
            [0.0, dt3 / 2.0, 0.0, dt2],
        ])
        self.mean = F @ self.mean
        self.P = F @ self.P @ F.T + Q
        self.t = now
        return self.mean[0], self.mean[1]

    def update(self, x, y):
        """Correct the state with a measurement; returns filtered (x, y)."""
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        R = np.diag([self._meas_var, self._meas_var])
        z = np.array([x, y], dtype=np.float64)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.mean = self.mean + K @ (z - H @ self.mean)
        self.P = (np.eye(4) - K @ H) @ self.P
        return self.mean[0], self.mean[1]

    @property
    def pos(self):
        return self.mean[0], self.mean[1]

# Timestamps in the stream are UTC (ISO-8601 with a trailing Z). Display them
# in Pacific time where a clock time is shown.
DISPLAY_TZ = ZoneInfo('America/Los_Angeles')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Read centroid stream files, sort by time, and assign '
                    'track ids by associating centroids across frames.'
    )
    parser.add_argument('--input-dir', default='s3_data')
    parser.add_argument('--input-glob', default='*.gz',
                        help='Glob for stream files; searched recursively '
                             'through all sub-directories of --input-dir.')
    # Region of interest: keep centroids with x_min <= x <= x_max and
    # y_min < y < y_max (mirrors plot_s3_centroids.py defaults).
    parser.add_argument('--x-min', type=float, default=0.0)
    parser.add_argument('--x-max', type=float, default=5.0)
    parser.add_argument('--y-min', type=float, default=-5.0)
    parser.add_argument('--y-max', type=float, default=5.0)
    parser.add_argument('--time-window', type=float, default=-1.0,
                        help='Length of the window in seconds, measured from '
                             '--start-clock (or the earliest file if not set). '
                             'Use -1 (default) or any value <= 0 for no end '
                             'limit.')
    parser.add_argument('--start-clock', default='',
                        help='PST wall-clock time to start at, e.g. '
                             '"15:50:00". Defaults to the beginning of the '
                             'gz files. The date is taken from the earliest '
                             'file.')
    # Tracker parameters.
    parser.add_argument('--max-match-distance', type=float, default=1.1,
                        help='Fixed max distance (m) between a track prediction '
                             'and a centroid for them to be associated.')
    parser.add_argument('--track-timeout-seconds', type=float, default=10.0,
                        help='How long a track can be lost (no detection) and '
                             'still be reconnected: it coasts (stays active) '
                             'for this long, then stays revivable for this long '
                             'after retirement.')
    parser.add_argument('--roi-rescue', action=argparse.BooleanOptionalAction,
                        default=True,
                        help='When a detection appears inside the ROI and did '
                             'not match within --max-match-distance, attach it '
                             'to the nearest active track within '
                             '--roi-rescue-distance instead of spawning a new '
                             'track (reduces in-ROI fragmentation).')
    parser.add_argument('--roi-rescue-distance', type=float, default=3.0,
                        help='Wider association distance (m) used by the '
                             'in-ROI rescue pass.')
    parser.add_argument('--revive', action=argparse.BooleanOptionalAction,
                        default=True,
                        help='Revive a recently-dead in-ROI track when a new '
                             'detection appears in the ROI interior (did not '
                             'enter from outside), instead of spawning a new '
                             'track id.')
    parser.add_argument('--revive-distance', type=float, default=1.0,
                        help='Max distance (m) between a dead track and a new '
                             'interior detection to revive it.')
    parser.add_argument('--entry-band-width', type=float, default=0.5,
                        help='Width (m) of the outer entry band where new '
                             'tracks may start: within this distance of the '
                             'top y (--y-max), bottom y (--y-min), or far x '
                             '(--x-max) edge of the loading ROI. The wall side '
                             '(small x) is not an entry edge.')
    parser.add_argument('--kalman', action=argparse.BooleanOptionalAction,
                        default=True,
                        help='Use a constant-velocity Kalman filter for '
                             'prediction, association, and smoothing '
                             '(--no-kalman falls back to last-position '
                             'nearest-neighbour).')
    parser.add_argument('--kalman-meas-std', type=float, default=0.15,
                        help='Measurement noise std (m) of the centroids; '
                             'larger = more smoothing.')
    parser.add_argument('--kalman-accel-std', type=float, default=0.3,
                        help='Process noise: expected acceleration std '
                             '(m/s^2); larger = more responsive to turns.')
    parser.add_argument('--coast-velocity-decay', type=float, default=0.7,
                        help='Per-second factor (<=1.0) applied to a track''s '
                             'velocity while it is coasting (no detections), so '
                             'the Kalman prediction does not drift away. 1.0 '
                             'disables decay; smaller settles toward the last '
                             'known position faster.')
    parser.add_argument('--min-track-frames', type=int, default=2,
                        help='Drop tracks observed in fewer than this many '
                             'frames (filters detection flicker).')
    parser.add_argument('--confirm-frames', type=int, default=3,
                        help='In a crowded cluster, a new detection becomes a '
                             'tentative track that needs this many detections '
                             'to be confirmed (1 disables the delay).')
    parser.add_argument('--cluster-radius', type=float, default=0.5,
                        help='Radius (m) used to detect a crowded cluster: if '
                             'a new detection has this many nearby active '
                             'tracks it is treated as tentative.')
    parser.add_argument('--cluster-min-tracks', type=int, default=2,
                        help='Number of active tracks within --cluster-radius '
                             'of a new detection that triggers tentative '
                             '(delayed) spawning.')
    parser.add_argument('--min-separation', type=float, default=0.6,
                        help='An unmatched detection within this distance (m) '
                             'of an existing track is treated as a duplicate/'
                             'split centroid (noise) and not spawned as a new '
                             'track. 0 disables.')
    parser.add_argument('--make-plot', action='store_true', default=False,
                        help='Also render a trajectory plot of the tracks.')
    parser.add_argument('--plot-output', default='s3_data_plots/trajectories.png',
                        help='Output path for the trajectory plot.')
    parser.add_argument('--make-video', action='store_true', default=False,
                        help='Also render a video of the tracks with fading '
                             'trails behind each person.')
    parser.add_argument('--video-output', default='s3_data_plots/track_trails.mp4',
                        help='Output path for the trajectory video.')
    parser.add_argument('--make-debug-video', action='store_true', default=False,
                        help='Render a minimal debug video: raw detections '
                             'from the data (gray dots) plus the event-boundary '
                             'lines, with no tracking, ids, trails, or colors.')
    parser.add_argument('--debug-video-output',
                        default='s3_data_plots/debug.mp4',
                        help='Output path for the minimal debug video.')
    parser.add_argument('--video-y-min', type=float, default=None,
                        help='Override the video view lower y bound (m) for '
                             'debugging, e.g. 0 to show only y>0. Does not '
                             'affect tracking/ROI. Defaults to --y-min.')
    parser.add_argument('--video-y-max', type=float, default=None,
                        help='Override the video view upper y bound (m). '
                             'Defaults to --y-max.')
    parser.add_argument('--trail-length', type=int, default=15,
                        help='How many past frames of a track stay visible as '
                             'a fading trail.')
    parser.add_argument('--death-fade-frames', type=int, default=15,
                        help='After a track ends, how many frames its track id '
                             'lingers at the last position, fading out in '
                             'black.')
    parser.add_argument('--circle-radius', type=float, default=0.15,
                        help='Drawn radius (m) of each person marker.')
    parser.add_argument('--fps', type=int, default=1,
                        help='Output video frames per second.')
    parser.add_argument('--playback-speed', type=float, default=2.0,
                        help='Real seconds of data shown per second of video '
                             '(data is ~1 Hz, so >1 keeps the clip watchable).')
    parser.add_argument('--make-outlier-videos', action='store_true',
                        default=False,
                        help='Render one short clip per outlier track (duration '
                             '>= --outlier-percentile), named <trackID>_<dur>s.mp4.')
    parser.add_argument('--outlier-percentile', type=float, default=95.0,
                        help='Render outlier clips for tracks whose duration is '
                             'at or above this percentile of all durations.')
    parser.add_argument('--outlier-pad-seconds', type=float, default=3.0,
                        help='Seconds of context before the track starts and '
                             'after it ends in each outlier clip.')
    parser.add_argument('--outlier-output-dir', default='s3_data_plots/outliers',
                        help='Directory for the per-outlier clips.')
    parser.add_argument('--dpi', type=int, default=160)
    parser.add_argument('--verbose', '-v', action='store_true', default=False,
                        help='Print status/progress messages to stderr. Off by '
                             'default so the terminal stays clean.')
    parser.add_argument('--diagnostics', action='store_true', default=False,
                        help='Print tracker quality stats and write a '
                             'diagnostics figure (frame intervals + track '
                             'length/dwell histograms).')
    parser.add_argument('--diagnostics-output',
                        default='s3_data_plots/diagnostics.png',
                        help='Output path for the diagnostics figure.')
    parser.add_argument('--bin-minutes', type=float, default=30.0,
                        help='Bin size (minutes) for the traffic counts '
                             '(always computed).')
    parser.add_argument('--traffic-output',
                        default='s3_data_plots/traffic.png',
                        help='Output path for the booth-traffic chart.')
    parser.add_argument('--make-events', action='store_true', default=False,
                        help='Detect track events (death-near-wall and '
                             'long-dwell) and write a 2D event plot + '
                             'duration histogram.')
    parser.add_argument('--events-output', default='s3_data_plots/events.png',
                        help='Output path for the events plot.')
    parser.add_argument('--event-death-x', type=float, default=0.8,
                        help='A track that ends with last x below this (m) '
                             'counts as a death-near-wall event.')
    parser.add_argument('--event-x-max', type=float, default=4.5,
                        help='Outer x bound (m) of the event region of '
                             'interest; points beyond it are not in the ROI.')
    parser.add_argument('--event-min-duration', type=float, default=10.0,
                        help='A track lasting longer than this (s) counts as a '
                             'long-dwell event; shorter counts as short-lived '
                             '(drawn in red on the plot).')
    parser.add_argument('--event-max-duration', type=float, default=300.0,
                        help='Upper bound (s) on in-ROI dwell, applied to ALL '
                             'outputs (visitors, plots, video, events, '
                             'outliers). Default 300 (5 minutes); drops '
                             'stationary artifacts. Use -1 or <=0 to disable.')
    parser.add_argument('--event-y-min', type=float, default=-2.5,
                        help='Lower y bound (m) for both event types.')
    parser.add_argument('--event-y-max', type=float, default=2.5,
                        help='Upper y bound (m) for both event types.')
    parser.add_argument('--remove-corner-stationary',
                        action=argparse.BooleanOptionalAction, default=True,
                        help='Remove (from ALL outputs) tracks that are '
                             'stationary within --stationary-corner-radius of '
                             'the corner (x=--event-death-x, y=--event-y-max).')
    parser.add_argument('--stationary-corner-radius', type=float, default=0.7,
                        help='Radius (m) of the corner exclusion circle around '
                             '(--event-death-x, --event-y-max).')
    parser.add_argument('--corner-dwell-minutes', type=float, default=1.0,
                        help='Remove a track if it spends more than this many '
                             'minutes inside the corner circle.')
    return parser.parse_args()


def parse_timestamp(text: str) -> float:
    """Parse an ISO-8601 timestamp into seconds since the epoch."""
    try:
        return datetime.fromisoformat(text.replace('Z', '+00:00')).timestamp()
    except (ValueError, AttributeError):
        return 0.0


def open_stream(path: Path):
    """Open a stream file, transparently handling real gzip and plain text."""
    with path.open('rb') as probe:
        magic = probe.read(2)
    if magic == b'\x1f\x8b':
        return gzip.open(path, 'rt', encoding='utf-8')
    return path.open('r', encoding='utf-8')


def parse_filename_timestamp(path: Path):
    """Extract the UTC timestamp embedded in a stream filename.

    Returns epoch seconds, or None if no timestamp is found.
    """
    match = FILENAME_TIME_RE.search(path.name)
    if not match:
        return None
    year, month, day, hour, minute, second = (int(g) for g in match.groups())
    try:
        dt = datetime(year, month, day, hour, minute, second,
                      tzinfo=timezone.utc)
    except ValueError:
        return None
    return dt.timestamp()


def resolve_start_clock(text: str, earliest_ts: float) -> float:
    """Resolve a 'HH:MM:SS' PST clock string to an epoch timestamp.

    The date is taken from the earliest file's timestamp (in PST).
    """
    earliest_dt = datetime.fromtimestamp(earliest_ts, DISPLAY_TZ)
    parts = [int(p) for p in text.strip().split(':')]
    while len(parts) < 3:
        parts.append(0)
    hour, minute, second = parts[0], parts[1], parts[2]
    start_dt = earliest_dt.replace(hour=hour, minute=minute, second=second,
                                   microsecond=0)
    return start_dt.timestamp()


def compute_window(paths, args):
    """Determine the [start_ts, end_ts] time window and prefilter the files.

    Returns (kept_paths, start_ts, end_ts). start_ts/end_ts are epoch seconds
    (end may be +inf). When no filename timestamps are found, the window is
    disabled and all files are kept.
    """
    stamped = [(parse_filename_timestamp(path), path) for path in paths]
    known = [ts for ts, _ in stamped if ts is not None]
    if not known:
        if args.start_clock or (args.time_window and args.time_window > 0.0):
            _log('  time window requested but no filename timestamps found; '
                  'processing all files.', flush=True)
        return paths, None, None

    earliest = min(known)
    if args.start_clock:
        start_ts = resolve_start_clock(args.start_clock, earliest)
    else:
        start_ts = earliest

    if args.time_window and args.time_window > 0.0:
        end_ts = start_ts + args.time_window
    else:
        end_ts = float('inf')

    # Coarse file prefilter: include the file that covers `start_ts` (the
    # latest file whose timestamp is <= start_ts) through end_ts. Precise
    # trimming happens at the frame level in load_frames.
    anchor = earliest
    for ts in sorted(known):
        if ts <= start_ts:
            anchor = ts
        else:
            break
    kept = [
        path for ts, path in stamped
        if ts is None or (anchor <= ts <= end_ts)
    ]
    start_clock = datetime.fromtimestamp(start_ts, DISPLAY_TZ).strftime('%H:%M:%S')
    if end_ts == float('inf'):
        window_desc = 'to end of data'
    else:
        end_clock = datetime.fromtimestamp(end_ts, DISPLAY_TZ).strftime('%H:%M:%S')
        window_desc = f'to {end_clock} PST'
    _log(f'  time window: {len(kept)}/{len(paths)} files kept '
          f'(from {start_clock} PST {window_desc}).', flush=True)
    return kept, start_ts, end_ts


def load_frames(args):
    """Load every frame under --input-dir, ROI-filtered and sorted by time."""
    input_dir = Path(args.input_dir)
    paths = sorted(input_dir.rglob(args.input_glob))
    if not paths:
        raise FileNotFoundError(
            f'No files matching {args.input_glob!r} found under {input_dir} '
            f'(searched recursively)'
        )
    paths, start_ts, end_ts = compute_window(paths, args)
    _log(f'Loading centroid frames from {len(paths)} file(s) in {input_dir}...',
          flush=True)

    frames = []
    n_paths = len(paths)
    for file_i, path in enumerate(paths, start=1):
        _progress(f'loading files: {file_i}/{n_paths}')
        with open_stream(path) as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue

                time_sec = parse_timestamp(payload.get('timeOfCapture', ''))
                # Precise per-frame trim to the requested time window.
                if start_ts is not None and not (start_ts <= time_sec <= end_ts):
                    continue
                points = []
                for centroid in payload.get('centroids', []):
                    try:
                        x = float(centroid[0])
                        y = float(centroid[1])
                    except (TypeError, ValueError, IndexError):
                        continue
                    if (
                        args.x_min <= x <= args.x_max
                        and args.y_min < y < args.y_max
                    ):
                        points.append((x, y))
                frames.append({'time_sec': time_sec, 'points': points})

    frames.sort(key=lambda frame: frame['time_sec'])
    _progress(f'loaded {len(frames)} frames', done=True)
    _log(f'  loaded {len(frames)} frames', flush=True)
    return frames


def track_frames(frames, args):
    """Greedy nearest-neighbour tracker.

    Returns a list of finished tracks. Each track is a dict with:
        id           : internal creation id (not the final display number)
        start_time   : epoch seconds of first observation
        points       : list of (t_index, time_sec, x, y)
    """
    active = []          # tracks still eligible for matching
    finished = []        # retired tracks (final output)
    dead_pool = []       # recently retired tracks, still revivable
    next_track_id = 0
    use_kalman = args.kalman

    def track_pos(track):
        """Current position used for gating / near-wall checks."""
        if use_kalman:
            return track['kf'].pos
        return track['last_xy']

    def last_pos(track):
        """Last observed (recorded) position of a track."""
        p = track['points'][-1]
        return p[2], p[3]

    def entered_from_outside(x, y):
        """True if a point lies in the outer entry band: within
        --entry-band-width of the top y (--y-max), bottom y (--y-min), or far x
        (--x-max) edge of the loading ROI. New tracks may start only here. The
        wall side (small x) is not an entry edge, so interior/near-wall points
        return False."""
        w = args.entry_band_width
        return (y >= args.y_max - w
                or y <= args.y_min + w
                or x >= args.x_max - w)

    def died_in_roi(track):
        x, y = last_pos(track)
        return (0.0 <= x <= args.event_x_max
                and args.event_y_min < y < args.event_y_max)

    def retire_stale(now_sec):
        nonlocal active
        still_active = []
        for track in active:
            if now_sec - track['last_time'] > args.track_timeout_seconds:
                # Retired, but still revivable for another timeout window.
                track['retired_at'] = now_sec
                dead_pool.append(track)
            else:
                still_active.append(track)
        active = still_active

    def prune_dead_pool(now_sec):
        nonlocal dead_pool
        kept = []
        for track in dead_pool:
            if now_sec - track['retired_at'] > args.track_timeout_seconds:
                finished.append(track)
            else:
                kept.append(track)
        dead_pool = kept

    def try_revive(x, y, now_sec):
        """Return a revivable dead track for an interior detection at (x, y),
        or None. Picks the closest in-ROI track within distance/time."""
        best = None
        best_dist_sq = args.revive_distance * args.revive_distance
        for track in dead_pool:
            if now_sec - track['retired_at'] > args.track_timeout_seconds:
                continue
            if not died_in_roi(track):
                continue
            lx, ly = last_pos(track)
            dist_sq = (lx - x) ** 2 + (ly - y) ** 2
            if dist_sq <= best_dist_sq:
                best_dist_sq = dist_sq
                best = track
        return best

    n_frames = len(frames)
    for t_index, frame in enumerate(frames):
        if t_index % 500 == 0 or t_index == n_frames - 1:
            _progress(f'tracking frames: {t_index + 1}/{n_frames}')
        now = frame['time_sec']
        retire_stale(now)
        prune_dead_pool(now)

        # Kalman: advance every active track's prediction to `now` so both the
        # association gate and any coasting use the predicted position. Tracks
        # that are already coasting get their velocity decayed so the
        # prediction settles near the last known position instead of drifting.
        if use_kalman:
            for track in active:
                if track['kf'].pos[0] < args.event_death_x:
                    # Near the wall (death zone) people decelerate/stop, so
                    # freeze the prediction (no motion) whether or not the
                    # track is coasting. This stops the constant-velocity model
                    # from overshooting through the wall and losing the track.
                    decay = 0.0
                elif track.get('misses', 0) > 0:
                    # Coasting away from the wall: decay velocity gently so the
                    # prediction settles instead of drifting.
                    decay = args.coast_velocity_decay
                else:
                    decay = 1.0
                track['pred'] = track['kf'].predict(now, velocity_decay=decay)

        def record_match(track, x, y):
            """Attach detection (x, y) to `track` at the current frame."""
            if use_kalman and x >= args.event_death_x:
                # Outside the death zone: Kalman-filter (smooth) the position.
                fx, fy = track['kf'].update(x, y)
                track['points'].append((t_index, now, fx, fy))
            else:
                # Death zone (or no Kalman): record the RAW centroid and reset
                # the filter to it with zero velocity (people turn here).
                track['points'].append((t_index, now, x, y))
                track['last_xy'] = (x, y)
                if use_kalman:
                    track['kf'] = KalmanCV(x, y, now, args.kalman_meas_std,
                                           args.kalman_accel_std)
            track['last_time'] = now
            track['misses'] = 0
            if track.get('tentative'):
                track['confirm_count'] = track.get('confirm_count', 1) + 1
                if track['confirm_count'] >= args.confirm_frames:
                    track['tentative'] = False

        detections = frame['points']
        # Build candidate (distance^2, track_pos, det_pos) pairs within a fixed
        # match distance. A detection is a candidate if it is within the gate
        # of EITHER the track's prediction OR its last observed position, and
        # the match cost is the smaller of the two. This lets steady walkers
        # match via the prediction while turn-arounds/stops (where the
        # constant-velocity prediction overshoots) still match via the last
        # position. Confirmed (mature) tracks are tier 0 and claim detections
        # before tentative (tier 1) tracks.
        gate_sq = args.max_match_distance * args.max_match_distance
        candidates = []
        for ti, track in enumerate(active):
            px, py = track['pred'] if use_kalman else track['last_xy']
            lx, ly = last_pos(track)
            tier = 1 if track.get('tentative', False) else 0
            for di, (dx, dy) in enumerate(detections):
                d_pred = (px - dx) ** 2 + (py - dy) ** 2
                d_last = (lx - dx) ** 2 + (ly - dy) ** 2
                dist_sq = min(d_pred, d_last)
                if dist_sq <= gate_sq:
                    candidates.append((tier, dist_sq, ti, di))
        candidates.sort(key=lambda c: (c[0], c[1]))

        matched_tracks = set()
        matched_dets = set()
        for tier, dist_sq, ti, di in candidates:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            x, y = detections[di]
            record_match(active[ti], x, y)

        # Rescue pass: a detection that appears INSIDE the ROI (did not enter
        # from outside) but didn't match within max-match-distance is likely a
        # fragment of an existing track whose prediction drifted. Attach it to
        # the nearest still-unmatched active track within a wider rescue
        # distance before it can spawn a new track. (Genuine visitors establish
        # their track outside the ROI and walk in, so an interior appearance is
        # treated as continuation, not a new person.)
        if args.roi_rescue and args.roi_rescue_distance > 0.0:
            rescue_sq = args.roi_rescue_distance * args.roi_rescue_distance
            rescue_cands = []
            for di, (dx, dy) in enumerate(detections):
                if di in matched_dets or entered_from_outside(dx, dy):
                    continue
                for ti, track in enumerate(active):
                    if ti in matched_tracks:
                        continue
                    px, py = track['pred'] if use_kalman else track['last_xy']
                    lx, ly = last_pos(track)
                    d = min((px - dx) ** 2 + (py - dy) ** 2,
                            (lx - dx) ** 2 + (ly - dy) ** 2)
                    if d <= rescue_sq:
                        rescue_cands.append((d, ti, di))
            rescue_cands.sort(key=lambda c: c[0])
            for d, ti, di in rescue_cands:
                if ti in matched_tracks or di in matched_dets:
                    continue
                matched_tracks.add(ti)
                matched_dets.add(di)
                x, y = detections[di]
                record_match(active[ti], x, y)

        # Update unmatched pre-existing tracks. A tentative (cluster-born,
        # unconfirmed) track must be seen in consecutive frames: if it misses a
        # frame before being confirmed, discard it. Confirmed/normal tracks
        # just accumulate a coasting miss.
        surviving = []
        for ti, track in enumerate(active):
            if ti not in matched_tracks:
                if track.get('tentative'):
                    continue  # drop unconfirmed tentative track on a miss
                track['misses'] = track.get('misses', 0) + 1
            surviving.append(track)
        active = surviving

        # Unmatched detections: try to revive a recently-dead in-ROI track if
        # the detection appeared in the ROI interior (did not enter from
        # outside); otherwise start a new track.
        for di, (x, y) in enumerate(detections):
            if di in matched_dets:
                continue

            # Duplicate/split suppression: an unmatched detection sitting very
            # close to an existing active track is almost certainly a second
            # centroid of that same person, so treat it as noise rather than
            # spawning (or reviving) a new track.
            if args.min_separation > 0.0:
                ms_sq = args.min_separation * args.min_separation
                is_duplicate = False
                for tr in active:
                    tpx, tpy = track_pos(tr)
                    if (tpx - x) ** 2 + (tpy - y) ** 2 <= ms_sq:
                        is_duplicate = True
                        break
                if is_duplicate:
                    continue

            if args.revive and not entered_from_outside(x, y):
                revived = try_revive(x, y, now)
                if revived is not None:
                    dead_pool.remove(revived)
                    if use_kalman and x >= args.event_death_x:
                        # Bring the frozen filter to now, then correct with the
                        # new measurement, keeping the original track id.
                        revived['kf'].predict(now, velocity_decay=0.0)
                        fx, fy = revived['kf'].update(x, y)
                        revived['points'].append((t_index, now, fx, fy))
                        revived['pred'] = (fx, fy)
                    else:
                        # Death zone (or no Kalman): raw centroid, reset filter.
                        revived['points'].append((t_index, now, x, y))
                        revived['last_xy'] = (x, y)
                        if use_kalman:
                            revived['kf'] = KalmanCV(x, y, now,
                                                     args.kalman_meas_std,
                                                     args.kalman_accel_std)
                            revived['pred'] = (x, y)
                    revived['last_time'] = now
                    revived['misses'] = 0
                    active.append(revived)
                    continue

            # A new track may only start in the outer entry band; people walk
            # into the ROI from the perimeter, they do not materialize in the
            # interior or at the wall. A detection that reaches here outside the
            # band (not matched, rescued, or revived) is a fragment -> drop it.
            if not entered_from_outside(x, y):
                continue

            # If the detection appears inside a crowded cluster of existing
            # tracks, don't commit a new track immediately: make it tentative
            # and require a few confirming detections, since it may be a
            # split/ghost of the nearby tracks rather than a genuine new
            # person.
            cr_sq = args.cluster_radius * args.cluster_radius
            nearby = 0
            for tr in active:
                tpx, tpy = track_pos(tr)
                if (tpx - x) ** 2 + (tpy - y) ** 2 <= cr_sq:
                    nearby += 1
            tentative = (args.confirm_frames > 1
                         and nearby >= args.cluster_min_tracks)

            new_track = {
                'id': next_track_id,
                'start_time': now,
                'last_time': now,
                'last_xy': (x, y),
                'points': [(t_index, now, x, y)],
                'misses': 0,
                'tentative': tentative,
                'confirm_count': 1,
            }
            if use_kalman:
                new_track['kf'] = KalmanCV(
                    x, y, now, args.kalman_meas_std, args.kalman_accel_std)
                new_track['pred'] = (x, y)
            active.append(new_track)
            next_track_id += 1

    finished.extend(active)
    finished.extend(dead_pool)

    # In-ROI dwell: the "duration" used everywhere is the time spent inside
    # the event ROI, not the full track lifetime.
    for track in finished:
        track['roi_duration'] = roi_dwell_seconds(track['points'], args)

    def mean_in_event_roi(track):
        xs = [p[2] for p in track['points']]
        ys = [p[3] for p in track['points']]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        return (0.0 <= mx < args.event_x_max
                and args.event_y_min < my < args.event_y_max)

    corner_r_sq = args.stationary_corner_radius * args.stationary_corner_radius

    def corner_stationary(track):
        """True if the track spends more than --corner-dwell-minutes inside
        either near-wall corner circle, around (event_death_x, event_y_max) or
        (event_death_x, event_y_min). Such a track lingers in a corner zone and
        is treated as an artifact."""
        pts = track['points']
        dwell_top = 0.0
        dwell_bot = 0.0
        for (ta, time_a, xa, ya), (tb, time_b, xb, yb) in zip(pts, pts[1:]):
            dt = time_b - time_a
            if ((xa - args.event_death_x) ** 2
                    + (ya - args.event_y_max) ** 2) <= corner_r_sq:
                dwell_top += dt
            if ((xa - args.event_death_x) ** 2
                    + (ya - args.event_y_min) ** 2) <= corner_r_sq:
                dwell_bot += dt
        limit = args.corner_dwell_minutes * 60.0
        return dwell_top > limit or dwell_bot > limit

    _progress(f'tracking frames: {len(frames)}/{len(frames)}', done=True)
    # Filter flicker, never-confirmed tentative tracks, over-long tracks
    # (likely stationary artifacts), tracks never inside the event ROI, and
    # tracks that sit stationary in the corner exclusion circle; order by
    # appearance.
    # Upper in-ROI dwell cap applied to ALL outputs (visitors, plots, video):
    # --event-max-duration (drops stationary artifacts / over-long tracks).
    dur_cap = args.event_max_duration
    finished = [
        track for track in finished
        if len(track['points']) >= args.min_track_frames
        and not track.get('tentative', False)
        and track['roi_duration'] >= args.event_min_duration
        and (dur_cap <= 0.0 or track['roi_duration'] <= dur_cap)
        and mean_in_event_roi(track)
        and not (args.remove_corner_stationary and corner_stationary(track))
    ]
    finished.sort(key=lambda track: (track['start_time'], track['points'][0][0]))
    return finished


def plot_trajectories(tracks, args):
    """Draw each track as a colored polyline with start/end markers."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(args.x_min, args.x_max)
    ax.set_ylim(args.y_min, args.y_max)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.grid(True, alpha=0.25)

    # The wall sits at x = 0 (mirrors plot_s3_centroids.py).
    ax.add_patch(
        Rectangle((0.0, args.y_min), 0.1, args.y_max - args.y_min,
                  facecolor='red', edgecolor='darkred', alpha=0.9,
                  linewidth=2.0, zorder=5)
    )
    ax.axvline(0.0, color='red', linewidth=2.5, alpha=0.8, zorder=4)

    n = max(len(tracks), 1)
    for i, track in enumerate(tracks):
        xs = [p[2] for p in track['points']]
        ys = [p[3] for p in track['points']]
        color = track_color(i)
        ax.plot(xs, ys, color=color, linewidth=1.0, alpha=0.7, zorder=2)
        ax.plot(xs[0], ys[0], marker='o', color='green', markersize=4,
                alpha=0.8, zorder=3)
        ax.plot(xs[-1], ys[-1], marker='x', color='red', markersize=5,
                alpha=0.8, zorder=3)

    # Describe the time span covered by the plotted tracks.
    if tracks:
        t0 = min(t['start_time'] for t in tracks)
        t1 = max(p[1] for t in tracks for p in t['points'])
        start_clock = datetime.fromtimestamp(t0, DISPLAY_TZ).strftime('%H:%M:%S')
        end_clock = datetime.fromtimestamp(t1, DISPLAY_TZ).strftime('%H:%M:%S')
        span = f'{start_clock}\u2013{end_clock} PST'
    else:
        span = 'no tracks'
    ax.set_title(f'Centroid trajectories ({len(tracks)} tracks, {span})')

    legend_handles = [
        Line2D([0], [0], marker='o', color='green', linestyle='none',
               markersize=6, label='track start'),
        Line2D([0], [0], marker='x', color='red', linestyle='none',
               markersize=7, label='track end'),
        Line2D([0], [0], color='red', linewidth=2.5, label='wall (x=0)'),
    ]
    ax.legend(handles=legend_handles, loc='upper right', fontsize=8)

    fig.tight_layout()
    output_path = Path(args.plot_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    _log(f'Wrote trajectory plot to {output_path}', flush=True)
    return output_path


def make_trail_video(tracks, frames, args, start_index=0, end_index=None,
                     output_path=None, title_prefix='', minimal=False):
    """Render a video where each person is a circle that leaves a fading trail.

    Renders the frame window [start_index, end_index] (defaults to all frames)
    to `output_path` (defaults to --video-output). `title_prefix` is prepended
    to the per-frame title. If `minimal` is True, draw only the track-id text
    at each detection plus the event-boundary lines (no trails, circles, or
    colors), for debugging.
    """
    if not frames:
        _log('No frames to animate.', flush=True)
        return None

    max_t = len(frames) - 1
    win_start = max(0, start_index)
    win_end = max_t if end_index is None else min(max_t, end_index)
    if win_end < win_start:
        win_end = win_start
    # Per-frame points. observed_by_frame holds frames where a track actually
    # had a detection; coasting_by_frame holds frames where a track is still
    # alive (coasting through a gap) but was not detected, positioned at its
    # last known location.
    observed_by_frame = {}
    coasting_by_frame = {}
    dying_by_frame = {}
    death_fade = max(args.death_fade_frames, 0)
    # Approved (active) visitor track ids, to highlight in-ROI detections.
    _deaths, _dwells, _ = classify_events(tracks, args)
    approved_ids = {e['id'] for e in _deaths} | {e['id'] for e in _dwells}
    for i, track in enumerate(tracks):
        display_id = i + 1  # matches the "Track N" numbering in the text output
        rgb = track_color(i)
        pts = track['points']
        for t_index, _time, x, y in pts:
            observed_by_frame.setdefault(t_index, []).append(
                (display_id, rgb, x, y))
        # Fill interior gaps (coasting) at the previous known position.
        for (t_a, _ta, x_a, y_a), (t_b, _tb, _xb, _yb) in zip(pts, pts[1:]):
            for tt in range(t_a + 1, t_b):
                coasting_by_frame.setdefault(tt, []).append(
                    (display_id, rgb, x_a, y_a))
        # After the track ends, linger its id at the final position, fading.
        t_last, _tl, x_last, y_last = pts[-1]
        for k in range(1, death_fade + 1):
            tt = t_last + k
            if tt > max_t:
                break
            alpha = 1.0 - k / (death_fade + 1)
            dying_by_frame.setdefault(tt, []).append(
                (display_id, x_last, y_last, alpha))

    trail = max(args.trail_length, 0)
    base_alpha = 0.9

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(args.x_min, args.x_max)
    vy_min = args.video_y_min if args.video_y_min is not None else args.y_min
    vy_max = args.video_y_max if args.video_y_max is not None else args.y_max
    ax.set_ylim(vy_min, vy_max)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.grid(True, alpha=0.25)
    ax.add_patch(
        Rectangle((0.0, args.y_min), 0.1, args.y_max - args.y_min,
                  facecolor='red', edgecolor='darkred', alpha=0.9,
                  linewidth=2.0, zorder=5)
    )
    ax.axvline(0.0, color='red', linewidth=2.5, alpha=0.8, zorder=4)
    # Dashed gray lines marking the event region of interest.
    draw_roi(ax, args)
    # Light-gray outer entry band where new tracks may start.
    _w = args.entry_band_width
    band_kw = dict(facecolor='lightgray', edgecolor='none', alpha=0.35, zorder=1)
    ax.add_patch(Rectangle((args.x_min, args.y_max - _w),
                           args.x_max - args.x_min, _w, **band_kw))   # top
    ax.add_patch(Rectangle((args.x_min, args.y_min),
                           args.x_max - args.x_min, _w, **band_kw))   # bottom
    ax.add_patch(Rectangle((args.x_max - _w, args.y_min), _w,
                           args.y_max - args.y_min, **band_kw))       # far x
    # Gray dashed circles marking the corner exclusion zones (top and bottom).
    ax.add_patch(Circle((args.event_death_x, args.event_y_max),
                        args.stationary_corner_radius, fill=False,
                        edgecolor='gray', linestyle='--', linewidth=1.2,
                        alpha=0.7, zorder=4))
    ax.add_patch(Circle((args.event_death_x, args.event_y_min),
                        args.stationary_corner_radius, fill=False,
                        edgecolor='gray', linestyle='--', linewidth=1.2,
                        alpha=0.7, zorder=4))
    ax.legend(loc='upper right', fontsize=8)

    span = max(args.x_max - args.x_min, args.y_max - args.y_min, 1e-6)
    marker_diameter_points = max(
        1.0,
        2.0 * args.circle_radius / span
        * min(fig.get_figwidth(), fig.get_figheight()) * 72.0,
    )
    marker_area = marker_diameter_points * marker_diameter_points
    # Three layers: faded trail (no edge), coasting tracks (hollow squares),
    # and the latest detected position (filled circle with a dark edge ring).
    trail_scatter = ax.scatter([], [], s=marker_area, edgecolors='none',
                               zorder=2)
    coast_scatter = ax.scatter([], [], s=marker_area, marker='s',
                               facecolors='none', linewidths=1.8, zorder=3)
    edge_width = max(1.0, marker_diameter_points * 0.12)
    current_scatter = ax.scatter([], [], s=marker_area, marker='o',
                                 edgecolors='black', linewidths=edge_width,
                                 zorder=4)
    # Yellow square around in-ROI detections of approved (active) tracks.
    active_roi_scatter = ax.scatter([], [], s=marker_area * 2.4, marker='s',
                                    facecolors='none', edgecolors='yellow',
                                    linewidths=2.0, zorder=5)
    title = ax.set_title('')
    empty_offsets = np.empty((0, 2), dtype=np.float64)
    empty_rgba = np.empty((0, 4), dtype=np.float64)
    id_labels = []  # Text artists for the current frame's track ids.

    # Offset labels just above each marker (in data units).
    label_dy = args.circle_radius * 1.4

    def draw_state(t_index):
        if minimal:
            # Debug view: raw detections from the data (gray dots) + boundary
            # lines (already drawn). No tracking, ids, trails, or colors.
            trail_scatter.set_offsets(empty_offsets)
            trail_scatter.set_facecolors(empty_rgba)
            coast_scatter.set_offsets(empty_offsets)
            coast_scatter.set_edgecolors(empty_rgba)
            active_roi_scatter.set_offsets(empty_offsets)
            raw = frames[t_index]['points']
            if raw:
                current_scatter.set_offsets(np.asarray(raw, dtype=np.float64))
                current_scatter.set_facecolors([(0.4, 0.4, 0.4, 0.9)] * len(raw))
            else:
                current_scatter.set_offsets(empty_offsets)
                current_scatter.set_facecolors(empty_rgba)
            for label in id_labels:
                label.remove()
            id_labels.clear()
            clock = datetime.fromtimestamp(frames[t_index]['time_sec'], DISPLAY_TZ)
            title.set_text(f'{title_prefix}{clock.strftime("%H:%M:%S")} PST | '
                           f'detections={len(raw)}')
            fig.canvas.draw()
            return np.asarray(fig.canvas.buffer_rgba())

        # --- Fading trail: past observed positions, excluding the current
        # frame (the current frame is drawn opaque by current_scatter). ---
        trail_offsets = []
        trail_colors = []
        for age in range(trail, 0, -1):
            ht = t_index - age
            if ht < 0:
                continue
            pts = observed_by_frame.get(ht)
            if not pts:
                continue
            alpha = base_alpha * (1.0 - age / (trail + 1)) if trail else base_alpha
            for _tid, rgb, x, y in pts:
                trail_offsets.append((x, y))
                trail_colors.append((rgb[0], rgb[1], rgb[2], alpha))
        if trail_offsets:
            trail_scatter.set_offsets(np.asarray(trail_offsets, dtype=np.float64))
            trail_scatter.set_facecolors(trail_colors)
        else:
            trail_scatter.set_offsets(empty_offsets)
            trail_scatter.set_facecolors(empty_rgba)

        # --- Latest detected positions: filled circle + dark edge ring. ---
        observed = observed_by_frame.get(t_index, [])
        if observed:
            current_scatter.set_offsets(
                np.asarray([(x, y) for _t, _r, x, y in observed],
                           dtype=np.float64))
            current_scatter.set_facecolors(
                [(rgb[0], rgb[1], rgb[2], 1.0) for _t, rgb, _x, _y in observed])
        else:
            current_scatter.set_offsets(empty_offsets)
            current_scatter.set_facecolors(empty_rgba)

        # --- Yellow square around in-ROI detections of approved (active)
        # tracks. ---
        active_roi = [
            (x, y) for tid, _r, x, y in observed
            if tid in approved_ids
            and args.event_y_min < y < args.event_y_max
            and 0.0 <= x < args.event_x_max
        ]
        if active_roi:
            active_roi_scatter.set_offsets(np.asarray(active_roi, dtype=np.float64))
        else:
            active_roi_scatter.set_offsets(empty_offsets)

        # --- Coasting tracks: alive but undetected this frame -> hollow
        # square (track-colored) at the last known position. ---
        coasting = coasting_by_frame.get(t_index, [])
        if coasting:
            coast_scatter.set_offsets(
                np.asarray([(x, y) for _t, _r, x, y in coasting],
                           dtype=np.float64))
            coast_scatter.set_edgecolors(
                [(rgb[0], rgb[1], rgb[2], 1.0) for _t, rgb, _x, _y in coasting])
        else:
            coast_scatter.set_offsets(empty_offsets)
            coast_scatter.set_edgecolors(empty_rgba)

        # --- Track-id labels for both observed and coasting tracks. ---
        for label in id_labels:
            label.remove()
        id_labels.clear()
        for tid, _rgb, x, y in observed:
            id_labels.append(
                ax.text(x, y + label_dy, str(tid), color='black',
                        fontsize=8, fontweight='bold', ha='center',
                        va='bottom', zorder=6,
                        bbox=dict(boxstyle='round,pad=0.1', facecolor='white',
                                  edgecolor='none', alpha=0.6)))
        for tid, _rgb, x, y in coasting:
            id_labels.append(
                ax.text(x, y + label_dy, str(tid), color='red',
                        fontsize=8, fontweight='bold', ha='center',
                        va='bottom', zorder=6,
                        bbox=dict(boxstyle='square,pad=0.1', facecolor='white',
                                  edgecolor='red', alpha=0.6)))
        # Ended tracks: id lingers in black, fading out.
        dying = dying_by_frame.get(t_index, [])
        for tid, x, y, alpha in dying:
            id_labels.append(
                ax.text(x, y + label_dy, str(tid), color='black',
                        fontsize=8, fontweight='bold', ha='center',
                        va='bottom', zorder=6, alpha=alpha))

        clock = datetime.fromtimestamp(frames[t_index]['time_sec'], DISPLAY_TZ)
        title.set_text(
            f'{title_prefix}{clock.strftime("%H:%M:%S")} PST | '
            f'active in ROI={len(active_roi)}'
        )
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    # Map output (video) frames to data frames over the window.
    t0 = frames[win_start]['time_sec']
    duration = max(frames[win_end]['time_sec'] - t0, 1e-6)
    speed = max(args.playback_speed, 1e-6)
    output_fps = max(int(round(args.fps)), 1)
    video_seconds = duration / speed
    num_video_frames = max(int(round(video_seconds * output_fps)), 1)
    data_times = np.asarray(
        [frames[i]['time_sec'] - t0 for i in range(win_start, win_end + 1)],
        dtype=np.float64,
    )
    video_data_times = np.arange(num_video_frames, dtype=np.float64) / output_fps * speed
    render_indices = np.clip(
        np.searchsorted(data_times, video_data_times, side='right') - 1,
        0, win_end - win_start,
    ) + win_start
    _log(
        f'Rendering {num_video_frames} frames covering {duration:.1f}s of data '
        f'at {speed:g}x ({output_fps} fps), trail={trail} frames...',
        flush=True,
    )

    fig.set_dpi(args.dpi)
    first_buffer = draw_state(int(render_indices[0]))
    height, width = first_buffer.shape[:2]

    ffmpeg_bin = (
        shutil.which('ffmpeg')
        or matplotlib.rcParams.get('animation.ffmpeg_path', 'ffmpeg')
    )
    output_path = Path(output_path) if output_path is not None else Path(args.video_output)
    # Resolve to an absolute path so a user-supplied name that starts with '-'
    # can never be parsed by ffmpeg as an option.
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # The command is an argv list (no shell), so shell metacharacters in any
    # element are passed literally and cannot inject commands.
    command = [
        ffmpeg_bin, '-y', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgba',
        '-s', f'{width}x{height}', '-r', str(output_fps),
        '-i', '-', '-an',
        '-vcodec', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20',
        str(output_path),
    ]
    # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
    process = subprocess.Popen(command, stdin=subprocess.PIPE, shell=False)

    cached_index = int(render_indices[0])
    cached_bytes = first_buffer.tobytes()
    last_pct = -1
    try:
        for video_index, data_index in enumerate(render_indices):
            data_index = int(data_index)
            if data_index != cached_index:
                cached_bytes = draw_state(data_index).tobytes()
                cached_index = data_index
            process.stdin.write(cached_bytes)
            pct = (video_index + 1) * 100 // num_video_frames
            if pct != last_pct:
                _progress(f'rendering video: {pct:3d}% '
                          f'({video_index + 1}/{num_video_frames} frames)')
                last_pct = pct
    finally:
        _progress('rendering video: done', done=True)
        process.stdin.close()
        returncode = process.wait()
    plt.close(fig)
    if returncode != 0:
        raise RuntimeError(f'ffmpeg exited with status {returncode}')
    _log(f'Wrote trajectory video to {output_path}', flush=True)
    return output_path


def make_outlier_videos(tracks, frames, args):
    """Render one short clip per outlier track, spanning a few seconds before
    the track starts to a few seconds after it ends. Outliers are the tracks
    whose duration is at or above the --outlier-percentile of all track
    durations. Each clip is named <trackID>.mp4."""
    if not frames or not tracks:
        return
    frame_times = np.asarray([f['time_sec'] for f in frames], dtype=np.float64)
    out_dir = Path(args.outlier_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pad = args.outlier_pad_seconds

    # Active-in-ROI (approved) tracks only.
    approved = approved_track_ids(tracks, args)
    durations = np.asarray(
        [t.get('roi_duration', roi_dwell_seconds(t['points'], args))
         for i, t in enumerate(tracks) if (i + 1) in approved],
        dtype=np.float64,
    )
    if not len(durations):
        _log('No active-in-ROI tracks for outlier clips.', flush=True)
        return
    # Print duration statistics over the active-in-ROI tracks.
    _log('Track duration statistics (active in ROI, s):', flush=True)
    _log(f'  count={len(durations)}  mean={durations.mean():.1f}  '
          f'median={np.median(durations):.1f}  max={durations.max():.1f}',
          flush=True)
    for p in (50, 75, 90, 95, 99):
        _log(f'  p{p}={np.percentile(durations, p):.1f}', flush=True)

    threshold = float(np.percentile(durations, args.outlier_percentile))
    _log(f'Outlier clips for tracks with duration >= p'
          f'{args.outlier_percentile:g} = {threshold:.1f}s.', flush=True)

    for i, track in enumerate(tracks):
        display_id = i + 1
        if display_id not in approved:
            continue
        duration = track.get('roi_duration',
                             roi_dwell_seconds(track['points'], args))
        if duration < threshold:
            continue
        first_time = track['points'][0][1]
        last_time = track['points'][-1][1]
        start_index = int(np.searchsorted(frame_times, first_time - pad, 'left'))
        end_index = int(np.searchsorted(frame_times, last_time + pad, 'right')) - 1
        start_index = max(0, start_index)
        end_index = min(len(frames) - 1, end_index)
        out_path = out_dir / f'{display_id}_{duration:.0f}s.mp4'
        title_prefix = f'Track {display_id} ({duration:.0f}s) | '
        _log(f'  outlier track {display_id} (dur {duration:.1f}s): '
              f'frames {start_index}..{end_index} -> {out_path}', flush=True)
        make_trail_video(tracks, frames, args, start_index=start_index,
                         end_index=end_index, output_path=out_path,
                         title_prefix=title_prefix)


def run_diagnostics(frames, tracks, args):
    """Print tracker-quality stats and write a diagnostics figure.

    Helps judge whether the tracker is doing a good job on ~1 Hz data:
      * frame-interval stats reveal the true sample rate and data gaps,
      * track-length / dwell distributions reveal flicker and fragmentation.
    """
    _log('\n=== DIAGNOSTICS ===', flush=True)

    # --- Frame intervals (true sample rate + gaps) ---
    times = np.asarray([f['time_sec'] for f in frames], dtype=np.float64)
    dts = np.diff(times) if len(times) > 1 else np.asarray([])
    if len(dts):
        median_dt = float(np.median(dts))
        _log('Frame intervals (s):')
        _log(f'  count={len(dts)}  median={median_dt:.3f}  '
              f'mean={dts.mean():.3f}  min={dts.min():.3f}  max={dts.max():.3f}')
        _log(f'  implied rate ~ {1.0 / median_dt:.2f} Hz' if median_dt > 0 else '')
        # A "gap" is an interval well beyond the typical cadence.
        gap_threshold = max(3.0 * median_dt, args.track_timeout_seconds)
        gaps = dts[dts > gap_threshold]
        _log(f'  gaps > {gap_threshold:.2f}s: {len(gaps)} '
              f'(largest {dts.max():.1f}s)')
        # Compare cadence to the matching gate: how far can a 1.4 m/s walker
        # move per frame vs the current gate?
        walk_per_frame = 1.4 * median_dt
        _log(f'  a 1.4 m/s walker moves ~{walk_per_frame:.2f} m/frame; '
              f'--max-match-distance={args.max_match_distance:.2f} m')
        if walk_per_frame > args.max_match_distance:
            _log('  WARNING: walkers move farther than the match gate -> '
                  'expect fragmentation. Consider raising --max-match-distance.')

    # --- Track length / dwell distributions (active-in-ROI tracks only) ---
    approved = approved_track_ids(tracks, args)
    active_tracks = [t for i, t in enumerate(tracks) if (i + 1) in approved]
    lengths = np.asarray([len(t['points']) for t in active_tracks], dtype=np.int64)
    durations = np.asarray(
        [t.get('roi_duration', roi_dwell_seconds(t['points'], args))
         for t in active_tracks],
        dtype=np.float64,
    )
    if len(lengths):
        short = int((lengths <= 2).sum())
        _log('Tracks:')
        _log(f'  total={len(lengths)}')
        _log(f'  length (frames): median={np.median(lengths):.0f}  '
              f'mean={lengths.mean():.1f}  max={lengths.max()}')
        _log(f'  dwell (s): median={np.median(durations):.1f}  '
              f'mean={durations.mean():.1f}  max={durations.max():.1f}')
        _log(f'  short tracks (<=2 frames): {short} '
              f'({100.0 * short / len(lengths):.0f}%)')
        if short / len(lengths) > 0.4:
            _log('  WARNING: many very short tracks -> flicker/fragmentation. '
                  'Consider raising --track-timeout-seconds or '
                  '--min-track-frames.')

    # --- Figure ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    if len(dts):
        clipped = np.clip(dts, 0, np.percentile(dts, 99))
        axes[0].hist(clipped, bins=40, color='#4c78a8')
        axes[0].set_title('Frame intervals')
        axes[0].set_xlabel('seconds between frames')
        axes[0].set_ylabel('count')
    if len(lengths):
        axes[1].hist(lengths, bins=range(1, int(lengths.max()) + 2),
                     color='#f58518')
        axes[1].set_title('Track length')
        axes[1].set_xlabel('frames per track')
        axes[1].set_ylabel('track count')
        axes[2].hist(np.clip(durations, 0, np.percentile(durations, 99)),
                     bins=40, color='#54a24b')
        axes[2].set_title('Track dwell time')
        axes[2].set_xlabel('seconds')
        axes[2].set_ylabel('track count')

    fig.tight_layout()
    output_path = Path(args.diagnostics_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    _log(f'Wrote diagnostics figure to {output_path}', flush=True)
    _log('===================\n', flush=True)


def approved_track_ids(tracks, args):
    """Ids (1-based) of the approved 'active in ROI' visitor tracks
    (death-near-wall or long-dwell), the set used for all stats/histograms."""
    deaths, dwells, _shorts = classify_events(tracks, args)
    return {e['id'] for e in deaths} | {e['id'] for e in dwells}


def classify_events(tracks, args):
    """Detect track events, each stamped with the track's latest timestamp at
    its last known position.

    Returns (deaths_near_wall, long_dwells, short_lived):
      * deaths_near_wall: track ended with last x < --event-death-x
      * long_dwells:      duration within [--event-min-duration,
                          --event-max-duration]  (the "selected" duration)
      * short_lived:      duration < --event-min-duration
    All require the last y to be within (--event-y-min, --event-y-max).
    """
    deaths = []
    dwells = []
    shorts = []
    max_dur = args.event_max_duration
    for i, track in enumerate(tracks):
        display_id = i + 1  # matches the "Track N" numbering elsewhere
        pts = track['points']
        _t_last, time_last, x_last, y_last = pts[-1]
        duration = track.get('roi_duration',
                             roi_dwell_seconds(pts, args))
        # Region-of-interest membership is based on the whole trajectory, not
        # just the last point: a track counts if it was EVER inside the ROI
        # box. x is bounded by event_x_max the same (strict) way y is bounded
        # by event_y_min/event_y_max.
        ever_in_roi = any(
            args.event_y_min < p[3] < args.event_y_max
            and 0.0 <= p[2] < args.event_x_max
            for p in pts
        )
        min_x = min(p[2] for p in pts)
        if not ever_in_roi:
            continue
        event = {
            'id': display_id,
            'time_sec': time_last,
            'x': x_last,
            'y': y_last,
            'duration': duration,
            'min_x': min_x,
        }
        if min_x < args.event_death_x:
            deaths.append(event)
        if duration < args.event_min_duration:
            shorts.append(event)
        elif max_dur <= 0.0 or duration <= max_dur:
            dwells.append(event)
    return deaths, dwells, shorts


def plot_events(tracks, args):
    """Plot track events on a 2D map and write a dwell-time duration histogram.
    Short-lived tracks are drawn in red (plot only)."""
    deaths, dwells, shorts = classify_events(tracks, args)
    dur_desc = (f'> {args.event_min_duration:g} s'
                if args.event_max_duration <= 0.0
                else f'{args.event_min_duration:g}-{args.event_max_duration:g} s')
    _log(f'Events: {len(deaths)} death-near-wall (x < {args.event_death_x} m), '
          f'{len(dwells)} long-dwell ({dur_desc}), '
          f'{len(shorts)} short-lived (< {args.event_min_duration:g} s).',
          flush=True)

    # Build the approved (non-excluded) events: each gets the time it entered
    # the ROI (x-axis) and its in-ROI dwell time (line height). Dwell is the
    # integrated time inside the ROI (track['roi_duration']) -- the same value
    # the survival filter and CSV use -- not the first-to-last elapsed span,
    # so it always respects --event-max-duration.
    death_ids = {e['id'] for e in deaths}
    dwell_ids = {e['id'] for e in dwells}
    approved_ids = death_ids | dwell_ids
    approved = []  # (track_id, entry_time_sec, dwell_sec, is_death)
    for i, track in enumerate(tracks):
        display_id = i + 1
        if display_id not in approved_ids:
            continue
        roi_pts = [
            p for p in track['points']
            if args.event_y_min < p[3] < args.event_y_max
            and 0.0 <= p[2] <= args.event_x_max
        ]
        if not roi_pts:
            continue
        entry_time = roi_pts[0][1]
        dwell = track.get('roi_duration', roi_dwell_seconds(track['points'], args))
        approved.append((display_id, entry_time, dwell, display_id in death_ids))

    fig, ax = plt.subplots(figsize=(12, 5))
    for display_id, entry_time, dwell, is_death in approved:
        x = datetime.fromtimestamp(entry_time, DISPLAY_TZ)
        color = '#ff7f0e' if is_death else '#1f77b4'
        ax.vlines(x, 0, dwell, color=color, linewidth=1.5, alpha=0.85)
        ax.annotate(str(display_id), (x, dwell), textcoords='offset points',
                    xytext=(0, 3), fontsize=7, fontweight='bold',
                    ha='center', va='bottom', color=color, rotation=90)

    ax.set_xlabel('time entered ROI (PST)')
    ax.set_ylabel('dwell time (s)')
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S', tz=DISPLAY_TZ))
    fig.autofmt_xdate()
    legend_handles = [
        Line2D([0], [0], color='#ff7f0e', linewidth=2,
               label=f'death near wall: {len(deaths)}'),
        Line2D([0], [0], color='#1f77b4', linewidth=2,
               label=f'long dwell ({dur_desc}): {len(dwells)}'),
    ]
    ax.legend(handles=legend_handles, loc='upper right', fontsize=8)
    ax.set_title('Approved tracks: ROI entry time vs dwell time')
    fig.tight_layout()

    output_path = Path(args.events_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    _log(f'Wrote events plot to {output_path}', flush=True)

    # Aggregate approved (survived) tracks for the histogram. A track that is
    # both a death and a long-dwell appears once.
    approved_by_id = {}
    for e in deaths:
        rec = approved_by_id.setdefault(
            e['id'], {'types': [], 'time': e['time_sec'], 'dur': e['duration']})
        rec['types'].append('death_near_wall')
    for e in dwells:
        rec = approved_by_id.setdefault(
            e['id'], {'types': [], 'time': e['time_sec'], 'dur': e['duration']})
        rec['types'].append('long_dwell')

    # Histogram of track in-ROI dwell times (count per bin).
    durations = [rec['dur'] for rec in approved_by_id.values()]
    hist_fig, hist_ax = plt.subplots(figsize=(8, 5))
    if durations:
        hist_ax.hist(durations, bins=30, color='#1f77b4',
                     edgecolor='black', alpha=0.8)
    hist_ax.set_xlabel('dwell time (s)')
    hist_ax.set_ylabel('number of tracks')
    hist_ax.set_title(f'Track dwell time ({len(durations)} tracks)')
    hist_ax.grid(True, alpha=0.3)
    hist_fig.tight_layout()
    hist_path = output_path.with_name(output_path.stem + '_duration_hist.png')
    hist_fig.savefig(hist_path, dpi=args.dpi)
    plt.close(hist_fig)
    _log(f'Wrote duration histogram to {hist_path}', flush=True)
    return output_path


def count_traffic(tracks, args):
    """Per-bin foot traffic: number of survived tracks counted once, in the bin
    where they first appear. The passed tracks are already the survived set
    (in-ROI dwell >= --event-min-duration, mean inside ROI, etc.)."""
    if not tracks:
        _log('No tracks to count.', flush=True)
        return
    bin_sec = max(args.bin_minutes * 60.0, 1.0)
    # (track_id, first-appearance time) for each survived track.
    visitors = [(i + 1, t['points'][0][1]) for i, t in enumerate(tracks)]

    t_min = min(birth for _, birth in visitors)
    t_max = max(birth for _, birth in visitors)
    bin_start0 = (t_min // bin_sec) * bin_sec

    _log(f'Foot traffic per {args.bin_minutes:g}-min bin '
          f'(new survived visitors by first appearance):', flush=True)
    _log('  time   new  new_ids', flush=True)
    bin_labels, new_counts = [], []
    b = bin_start0
    while b <= t_max:
        b_end = b + bin_sec
        new_ids = sorted(tid for tid, birth in visitors if b <= birth < b_end)
        label = datetime.fromtimestamp(b, DISPLAY_TZ).strftime('%H:%M')
        _log(f'  {label}  {len(new_ids):4d}  {new_ids}', flush=True)
        bin_labels.append(label)
        new_counts.append(len(new_ids))
        b = b_end
    _log(f'  total new visitors: {len(visitors)}', flush=True)

    fig, ax = plt.subplots(figsize=(max(8, len(bin_labels) * 0.5), 5))
    ax.bar(range(len(new_counts)), new_counts, color='#2ca02c',
           edgecolor='black', alpha=0.85)
    ax.set_xticks(range(len(bin_labels)))
    ax.set_xticklabels(bin_labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('new visitors')
    ax.set_xlabel('time (PST)')
    ax.set_title(f'Foot traffic per {args.bin_minutes:g}-min bin '
                 f'(total {len(visitors)})')
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    out_path = Path(args.traffic_output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=args.dpi)
    plt.close(fig)
    _log(f'Wrote foot-traffic chart to {out_path}', flush=True)
    return out_path


def main():
    args = parse_args()
    global _VERBOSE
    _VERBOSE = args.verbose
    frames = load_frames(args)
    if not frames:
        _log('No frames to track.')
        return
    tracks = track_frames(frames, args)
    _log(f'Built {len(tracks)} tracks '
          f'(min {args.min_track_frames} frames, gate '
          f'{args.max_match_distance} m, timeout {args.track_timeout_seconds} s, '
          f'kalman={args.kalman}).',
          flush=True)

    if args.diagnostics:
        run_diagnostics(frames, tracks, args)

    # Booth traffic is always computed.
    count_traffic(tracks, args)

    if args.make_plot:
        plot_trajectories(tracks, args)

    if args.make_events:
        plot_events(tracks, args)

    if args.make_video:
        make_trail_video(tracks, frames, args)

    if args.make_debug_video:
        make_trail_video(tracks, frames, args,
                         output_path=args.debug_video_output, minimal=True)

    if args.make_outlier_videos:
        make_outlier_videos(tracks, frames, args)


if __name__ == '__main__':
    main()
