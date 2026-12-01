"""Replay labelled rosbags through the node's decision path and sweep its temporal parameters.

The VLM runs once per sampled frame (``--sample-hz`` should match the node's real
inference rate, since the node drops frames it cannot keep up with). The cached
confidences are then pushed through the same vote window and E-Stop latch the node
uses, for every combination of ``--vote-window``, ``--threshold`` and ``--clear-frames``.

Labels CSV: ``bag,start,end`` rows marking anomaly intervals in seconds from the bag's
first image message. ``bag`` is the bag folder name; bags without rows are all normal.
"""

import argparse
from collections import deque
import csv
from dataclasses import dataclass
import itertools
from pathlib import Path
import statistics
import time

from PIL import Image as PILImage
import yaml

from watchtower_vlm.benchmark import add_engine_args, engine_from_args
from watchtower_vlm.latch import EStopLatch
from watchtower_vlm.vlm_engine import DEFAULT_PROMPT


@dataclass
class Frame:
    t: float            # seconds from the first image in the bag
    label: bool
    confidence: float   # max over prompts, as the node combines them
    answer: str
    latency_s: float


def load_labels(path) -> dict:
    intervals = {}
    if path is None:
        return intervals
    with open(path, newline='') as handle:
        for row in csv.DictReader(handle):
            start, end = float(row['start']), float(row['end'])
            if end <= start:
                raise ValueError(f'Interval end must be after start: {row}')
            intervals.setdefault(row['bag'].strip(), []).append((start, end))
    return intervals


def in_intervals(intervals, t: float) -> bool:
    return any(start <= t < end for start, end in intervals)


def read_frames(bag: Path, topic: str, sample_hz: float):
    """Yield ``(t, PIL image)`` for frames on ``topic``, at most ``sample_hz`` per bag second."""
    import cv2
    from cv_bridge import CvBridge
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    import rosbag2_py

    with open(bag / 'metadata.yaml') as handle:
        storage_id = yaml.safe_load(handle)['rosbag2_bagfile_information']['storage_identifier']
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=storage_id),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if topic not in types:
        raise ValueError(f'{bag} has no topic {topic}; topics: {sorted(types)}')
    msg_type = get_message(types[topic])
    compressed = types[topic].endswith('CompressedImage')
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))

    bridge = CvBridge()
    period = 1.0 / sample_hz
    first_ns, next_due = None, None
    while reader.has_next():
        _, data, stamp_ns = reader.read_next()
        first_ns = stamp_ns if first_ns is None else first_ns
        t = (stamp_ns - first_ns) / 1e9
        if next_due is not None and t < next_due - 1e-9:
            continue
        # Keep a fixed schedule so the average rate is sample_hz; resync after gaps.
        next_due = t + period if next_due is None or t - next_due >= period else next_due + period
        msg = deserialize_message(data, msg_type)
        if compressed:
            rgb = cv2.cvtColor(bridge.compressed_imgmsg_to_cv2(msg), cv2.COLOR_BGR2RGB)
        else:
            rgb = bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
        yield t, PILImage.fromarray(rgb)


def infer_bag(engine, bag: Path, topic: str, sample_hz: float, prompts, intervals) -> list:
    frames = []
    for t, image in read_frames(bag, topic, sample_hz):
        started = time.perf_counter()
        results = engine.evaluate_many(image, prompts)
        latency = time.perf_counter() - started
        worst = max(results, key=lambda r: r.confidence)
        frames.append(Frame(t, in_intervals(intervals, t), worst.confidence,
                            worst.raw_answer.strip(), latency))
    return frames


def simulate(confidences, vote_window: int, threshold: float, clear_frames: int) -> list:
    """E-Stop state after each frame, using the node's vote window and latch."""
    votes = deque(maxlen=vote_window)
    latch = EStopLatch(clear_frames)
    states = []
    for confidence in confidences:
        votes.append(confidence)
        states.append(latch.update(sum(votes) / len(votes) >= threshold))
    return states


def score(frames: list, states: list, intervals, sample_hz: float) -> dict:
    """Event- and frame-level metrics for one bag. Decisions take effect after inference latency."""
    decided_at = [f.t + f.latency_s for f in frames]
    durations = [b.t - a.t for a, b in zip(frames, frames[1:])] + [1.0 / sample_hz]

    delays, releases, detected = [], [], 0
    for start, end in intervals:
        hits = [d for d, s, f in zip(decided_at, states, frames) if s and start <= f.t < end]
        if hits:
            detected += 1
            delays.append(max(0.0, hits[0] - start))
            after = [d for d, s, f in zip(decided_at, states, frames) if not s and f.t >= end]
            if after:
                releases.append(after[0] - end)

    false_trips = sum(
        1 for i, (s, f) in enumerate(zip(states, frames))
        if s and (i == 0 or not states[i - 1]) and not in_intervals(intervals, f.t))
    return {
        'events': len(intervals), 'detected': detected, 'delays': delays, 'releases': releases,
        'false_trips': false_trips,
        'stop_outside_s': sum(d for d, s, f in zip(durations, states, frames)
                              if s and not f.label),
        'tp': sum(s and f.label for s, f in zip(states, frames)),
        'fp': sum(s and not f.label for s, f in zip(states, frames)),
        'fn': sum(not s and f.label for s, f in zip(states, frames)),
        'tn': sum(not s and not f.label for s, f in zip(states, frames)),
    }


def combine(scores: list) -> dict:
    total = {k: sum(s[k] for s in scores)
             for k in ('events', 'detected', 'false_trips', 'stop_outside_s', 'tp', 'fp', 'fn',
                       'tn')}
    delays = [d for s in scores for d in s['delays']]
    releases = [r for s in scores for r in s['releases']]
    total['mean_delay_s'] = statistics.mean(delays) if delays else float('nan')
    total['mean_release_s'] = statistics.mean(releases) if releases else float('nan')
    positives, negatives = total['tp'] + total['fn'], total['fp'] + total['tn']
    total['recall'] = total['tp'] / positives if positives else float('nan')
    total['fpr'] = total['fp'] / negatives if negatives else float('nan')
    return total


def sweep(bags: dict, vote_windows, thresholds, clear_frames_list, sample_hz: float) -> list:
    """``bags`` maps name -> (frames, intervals). Returns one row per parameter combination."""
    rows = []
    for vote_window, threshold, clear_frames in itertools.product(
            vote_windows, thresholds, clear_frames_list):
        scores = [score(frames, simulate([f.confidence for f in frames], vote_window,
                                         threshold, clear_frames), intervals, sample_hz)
                  for frames, intervals in bags.values()]
        rows.append({'vote_window': vote_window, 'threshold': threshold,
                     'clear_frames': clear_frames, **combine(scores)})
    # Safety first: most events caught, then fewest false trips, then fastest detection.
    rows.sort(key=lambda r: (-r['detected'], r['false_trips'], r['stop_outside_s'],
                             r['mean_delay_s'] if r['mean_delay_s'] == r['mean_delay_s']
                             else float('inf')))
    return rows


def print_sweep(rows: list):
    header = (f'{"vote":>4} {"thr":>5} {"clear":>5} | {"events":>7} {"delay_s":>7} '
              f'{"release_s":>9} {"false_trips":>11} {"stop_outside_s":>14} | '
              f'{"recall":>6} {"FPR":>5}')
    print(header)
    print('-' * len(header))
    for r in rows:
        print(f'{r["vote_window"]:>4} {r["threshold"]:>5.2f} {r["clear_frames"]:>5} | '
              f'{r["detected"]:>3}/{r["events"]:<3} {r["mean_delay_s"]:>7.2f} '
              f'{r["mean_release_s"]:>9.2f} {r["false_trips"]:>11} '
              f'{r["stop_outside_s"]:>14.1f} | {r["recall"]:>6.2f} {r["fpr"]:>5.2f}')


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bags', type=Path, nargs='+', help='rosbag2 folders')
    parser.add_argument('--labels', type=Path, help='CSV of bag,start,end anomaly intervals')
    parser.add_argument('--topic', default='/camera/image_raw')
    parser.add_argument('--sample-hz', type=float, default=3.0,
                        help="Frames inferred per bag second; match the node's inference rate")
    parser.add_argument('--prompt', action='append', dest='prompts')
    parser.add_argument('--ambiguous-confidence', type=float, default=0.5)
    parser.add_argument('--vote-window', type=int, nargs='+', default=[1, 2, 3, 5])
    parser.add_argument('--threshold', type=float, nargs='+', default=[0.5])
    parser.add_argument('--clear-frames', type=int, nargs='+', default=[1, 3, 5])
    parser.add_argument('--csv', type=Path, help='Write per-frame answers here')
    add_engine_args(parser)
    args = parser.parse_args(argv)

    prompts = args.prompts or [DEFAULT_PROMPT]
    labels = load_labels(args.labels)
    unknown = set(labels) - {bag.name for bag in args.bags}
    if unknown:
        parser.error(f'Labels reference bags that were not given: {sorted(unknown)}')

    engine = engine_from_args(args, ambiguous_confidence=args.ambiguous_confidence)
    engine.load()
    bags = {}
    for bag in args.bags:
        intervals = labels.get(bag.name, [])
        frames = infer_bag(engine, bag, args.topic, args.sample_hz, prompts, intervals)
        bags[bag.name] = (frames, intervals)
        latency = statistics.mean(f.latency_s for f in frames) * 1000 if frames else 0
        print(f'{bag.name}: {len(frames)} frames inferred, {len(intervals)} anomaly interval(s), '
              f'{latency:.0f} ms mean latency')

    if args.csv:
        with open(args.csv, 'w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['bag', 't', 'label', 'confidence', 'answer', 'latency_ms'])
            for name, (frames, _) in bags.items():
                for f in frames:
                    writer.writerow([name, f'{f.t:.3f}', int(f.label), f.confidence, f.answer,
                                     f'{f.latency_s * 1000:.1f}'])
    print()
    print_sweep(sweep(bags, args.vote_window, args.threshold, args.clear_frames, args.sample_hz))


if __name__ == '__main__':
    main()
