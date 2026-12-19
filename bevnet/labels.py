"""WaveTrack labels: chronological split, simulated missing annotations (random, as in
data_tools/simulate_dropped_annotations.py), BEV and per-view head/foot targets."""
import json

import numpy as np

from .heatmap import gaussian_target


def load_people(rec):
    """{frame: [person dict]} from annotations_positions/*.json (positionID + per-view boxes)."""
    people = {}
    for path in sorted(rec.labels.glob('*.json')):
        if path.stem.isdigit():
            with path.open(encoding='utf-8') as stream:
                people[int(path.stem)] = json.load(stream)
    return people


def ground_points(people, roi):
    """Metric (X, Y) of each person: an explicit metric position when the label has one (WaveTrackNew's
    reviewed labels store `position_m` with positionID None), otherwise positionID on the ROI grid."""
    points = []
    for person in people:
        metric = person.get('position_m', person.get('ground_m'))
        if metric is not None:
            if len(metric) != 2 or not np.all(np.isfinite(np.asarray(metric, dtype=float))):
                raise ValueError(f'invalid position_m {metric}')
            points.append((float(metric[0]), float(metric[1])))
            continue
        position = person.get('positionID')
        rows, cols = roi.shape
        if type(position) is not int or not 0 <= position < rows * cols:
            raise ValueError(f'invalid positionID {position}')
        row, col = divmod(position, cols)
        offset = 0 if roi.node_positions else 0.5
        points.append((roi.x0 + (col + offset) * roi.cell, roi.y0 + (row + offset) * roi.cell))
    return points


def chronological_split(frames, train_ratio):
    """First floor(ratio * n) labelled frames (in time) train, the rest test."""
    frames = sorted(frames)
    cut = int(np.floor(len(frames) * train_ratio + 1e-9))
    return frames[:cut], frames[cut:]


def drop_instances(people, ratio, frame, seed=1):
    """data_tools/simulate_dropped_annotations.py split_instances_by_ratio (instance mode): the same
    per-frame RNG stream, so frame f keeps the same people in every model's run."""
    n = len(people)
    n_drop = max(0, min(int(round(n * ratio)), n))
    if n == 0 or ratio <= 0 or n_drop == 0:
        return list(people), []
    rng = np.random.default_rng(np.random.SeedSequence([seed, frame, int(round(ratio * 1000))]))
    dropped = set(rng.choice(n, size=n_drop, replace=False).tolist())
    return ([p for i, p in enumerate(people) if i not in dropped],
            [p for i, p in enumerate(people) if i in dropped])


def view_annotations(rec, people_by_frame, frames, kind):
    """Per-view supervision tensors (F, N, 2, P, 2), normalised image coords, NaN padded.

    kind 'mvdet':  head / foot points (bbox top-centre and bottom-centre, clipped to the image).
    kind 'mvdetr': bbox corners (xmin, ymin) / (xmax, ymax), unclipped.
    viewNum k is camera Cam{k+1}, matched by name with the calibration.
    """
    cameras = {c.name.lower(): k for k, c in enumerate(rec.cams)}
    max_people = max([1] + [len(people_by_frame[f]) for f in frames])
    result = np.full((len(frames), len(rec.cams), 2, max_people, 2), np.nan, np.float32)
    for i, frame in enumerate(frames):
        for j, person in enumerate(people_by_frame[frame]):
            for view in person.get('views', []):
                k = cameras.get((view.get('camera') or f"Cam{int(view['viewNum']) + 1}").lower())
                if k is None:
                    continue
                box = np.array([view[key] for key in ('xmin', 'ymin', 'xmax', 'ymax')], dtype=float)
                if np.all(box == -1):
                    continue
                if not np.isfinite(box).all() or box[2] < box[0] or box[3] < box[1]:
                    raise ValueError(f'{frame}: invalid per-view bounding box {box}')
                width, height = rec.cams[k].image_size
                if kind == 'mvdet':
                    u = np.clip((box[0] + box[2]) / 2, 0, width - 1)
                    v = np.clip(box[[1, 3]], 0, height - 1)
                    result[i, k, :, j, 0] = 2 * u / (width - 1) - 1
                    result[i, k, :, j, 1] = 2 * v / (height - 1) - 1
                else:
                    result[i, k, :, j] = 2 * box.reshape(2, 2) / np.array([width - 1, height - 1]) - 1
    return result


def bev_target(grid, points, sigma_cells):
    return gaussian_target(grid, points, sigma_cells) if points else np.zeros(grid.shape, np.float32)


def simulate_missing(people, frames, ratio, seed=1):
    """{frame: kept people} for the train frames (random removal of `ratio` of each frame's people) and stats."""
    kept, stats = {}, dict(total=0, hidden=0)
    for f in frames:
        kept[f], hidden = drop_instances(people[f], ratio, f, seed)
        stats['total'] += len(people[f])
        stats['hidden'] += len(hidden)
    return kept, stats
