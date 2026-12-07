#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
import argparse
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Rectangle
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description='Plot tracked people counts and accumulated XY circles from tracked-location JSON.'
    )
    parser.add_argument('--input-dir', default='out_tracked_locations')
    parser.add_argument('--output-dir', default='out_tracked_locations_plots')
    parser.add_argument('--x-min', type=float, default=0.0)
    parser.add_argument('--x-max', type=float, default=4.0)
    parser.add_argument('--y-min', type=float, default=-3.0)
    parser.add_argument('--y-max', type=float, default=3.0)
    parser.add_argument('--circle-radius', type=float, default=0.12)
    parser.add_argument('--count-window-seconds', type=float, default=5.0)
    parser.add_argument('--frame-step', type=int, default=1)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--dpi', type=int, default=80)
    return parser.parse_args()


def timestamp_from_path(path: Path) -> float:
    stem = path.stem
    try:
        sec_text, nanosec_text = stem.split('_', 1)
        return float(sec_text) + float(nanosec_text) * 1e-9
    except ValueError:
        return 0.0


def load_frame(path: Path, args):
    with path.open('r', encoding='utf-8') as input_file:
        payload = json.load(input_file)

    stamp = payload.get('stamp', {})
    time_sec = float(stamp.get('seconds', timestamp_from_path(path)))
    points = []
    for person in payload.get('persons', []):
        if not bool(person.get('observed', True)):
            continue
        try:
            x = float(person['x'])
            y = float(person['y'])
            z = float(person['z'])
        except (KeyError, TypeError, ValueError):
            continue
        if args.x_min < x < args.x_max and args.y_min < y < args.y_max:
            points.append({
                'track_id': int(person.get('track_id', -1)),
                'x': x,
                'y': y,
                'z': z,
            })
    return {'path': path, 'time_sec': time_sec, 'points': points}


def load_frames(args):
    input_dir = Path(args.input_dir)
    paths = sorted(input_dir.glob('*.json'), key=timestamp_from_path)
    if not paths:
        raise FileNotFoundError(f'No JSON files found in {input_dir}')
    print(f'Loading {len(paths)} JSON frames from {input_dir}...')
    frames = []
    for index, path in enumerate(paths, start=1):
        frames.append(load_frame(path, args))
        if index == 1 or index == len(paths) or index % 250 == 0:
            print(f'  loaded {index}/{len(paths)} frames', flush=True)
    return frames


def majority_vote_by_time(times, values, window_seconds):
    if window_seconds <= 0.0:
        return list(values)

    voted = []
    start = 0
    for stop, time_sec in enumerate(times):
        while start < stop and times[start] < time_sec - window_seconds:
            start += 1
        window_values = values[start:stop + 1]
        counts = Counter(window_values)
        max_votes = max(counts.values())
        tied_values = {
            value
            for value, vote_count in counts.items()
            if vote_count == max_votes
        }
        for value in reversed(window_values):
            if value in tied_values:
                voted.append(value)
                break
    return voted


def plot_people_count(frames, args, output_dir: Path):
    t0 = frames[0]['time_sec']
    times = [frame['time_sec'] - t0 for frame in frames]
    counts = [len(frame['points']) for frame in frames]
    voted_counts = majority_vote_by_time(
        times,
        counts,
        args.count_window_seconds,
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(
        times,
        counts,
        color='#9ecae1',
        linewidth=1.0,
        alpha=0.65,
        label='raw count',
    )
    ax.plot(
        times,
        voted_counts,
        color='#1f77b4',
        linewidth=1.8,
        label=f'{args.count_window_seconds:.1f}s majority vote',
    )
    ax.set_xlabel('time (s)')
    ax.set_ylabel('number of people')
    ax.set_title('Tracked people in filtered area')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    output_path = output_dir / 'people_count_over_time.png'
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def make_accumulated_video(frames, args, output_dir: Path):
    t0 = frames[0]['time_sec']
    frame_step = max(1, args.frame_step)
    render_indices = list(range(0, len(frames), frame_step))
    if render_indices[-1] != len(frames) - 1:
        render_indices.append(len(frames) - 1)
    print(
        f'Rendering {len(render_indices)} video frames from {len(frames)} JSON frames '
        f'(frame_step={frame_step})...',
        flush=True,
    )

    frame_offsets = []
    cumulative_counts = []
    cumulative_points = []
    for frame in frames:
        offsets = np.asarray(
            [(point['x'], point['y']) for point in frame['points']],
            dtype=np.float64,
        ).reshape(-1, 2)
        frame_offsets.append(offsets)
        if len(offsets):
            cumulative_points.append(offsets)
        previous_count = cumulative_counts[-1] if cumulative_counts else 0
        cumulative_counts.append(previous_count + len(offsets))

    if cumulative_points:
        cumulative_offsets = np.vstack(cumulative_points)
    else:
        cumulative_offsets = np.empty((0, 2), dtype=np.float64)
    empty_offsets = np.empty((0, 2), dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(args.x_min, args.x_max)
    ax.set_ylim(args.y_min, args.y_max)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.grid(True, alpha=0.25)
    ax.add_patch(
        Rectangle(
            (0.0, -2.5),
            0.1,
            5.0,
            facecolor='#808080',
            edgecolor='black',
            alpha=0.25,
            linewidth=1.0,
            label='wall',
        )
    )
    marker_diameter_points = max(
        1.0,
        2.0
        * args.circle_radius
        / max(args.x_max - args.x_min, args.y_max - args.y_min, 1e-6)
        * min(fig.get_figwidth(), fig.get_figheight())
        * 72.0,
    )
    marker_area = marker_diameter_points * marker_diameter_points
    old_scatter = ax.scatter(
        [],
        [],
        s=marker_area,
        c='#4c78a8',
        alpha=0.10,
        edgecolors='none',
    )
    current_scatter = ax.scatter(
        [],
        [],
        s=marker_area,
        c='#f58518',
        alpha=0.75,
        edgecolors='black',
        linewidths=0.4,
    )
    title = ax.set_title('')

    def update(render_index):
        index = render_indices[render_index]
        if (
            render_index == 0
            or render_index == len(render_indices) - 1
            or (render_index + 1) % 100 == 0
        ):
            print(
                f'  rendering video frame {render_index + 1}/{len(render_indices)} '
                f'(json frame {index + 1}/{len(frames)})',
                flush=True,
            )

        frame = frames[index]
        current_offsets = frame_offsets[index]
        current_count = len(current_offsets)
        cumulative_count = cumulative_counts[index]
        old_count = cumulative_count - current_count
        old_scatter.set_offsets(
            cumulative_offsets[:old_count] if old_count else empty_offsets
        )
        current_scatter.set_offsets(
            current_offsets if current_count else empty_offsets
        )

        elapsed = frame['time_sec'] - t0
        title.set_text(
            f'Accumulated tracked positions | t={elapsed:.2f}s | people={len(frame["points"])}'
        )
        return old_scatter, current_scatter, title

    animation = FuncAnimation(
        fig,
        update,
        frames=len(render_indices),
        interval=1000 / args.fps,
        blit=True,
    )
    output_path = output_dir / 'accumulated_xy_circles.mp4'
    writer = FFMpegWriter(fps=args.fps, bitrate=1800)
    animation.save(output_path, writer=writer, dpi=args.dpi)
    plt.close(fig)
    return output_path


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = load_frames(args)
    count_plot = plot_people_count(frames, args, output_dir)
    video = make_accumulated_video(frames, args, output_dir)

    print(f'Wrote {count_plot}')
    print(f'Wrote {video}')


if __name__ == '__main__':
    main()
