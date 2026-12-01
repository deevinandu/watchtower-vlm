import math

from PIL import Image
import pytest

from watchtower_vlm.bag_evaluate import (
    Frame, infer_bag, load_labels, score, simulate, sweep)
from watchtower_vlm.vlm_engine import VLMEngine

BLUE, GREY = (0, 0, 255), (128, 128, 128)


class ColourModel:
    def query(self, image, prompt):
        return {'answer': 'Yes.' if image.getpixel((0, 0)) == BLUE else 'No.'}


def write_bag(path, colour_at, seconds=10.0, hz=10.0, topic='/camera/image_raw'):
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Image as ImageMsg

    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    writer.create_topic(rosbag2_py.TopicMetadata(
        name=topic, type='sensor_msgs/msg/Image', serialization_format='cdr'))
    for i in range(int(seconds * hz)):
        t = i / hz
        msg = ImageMsg(height=4, width=4, encoding='rgb8', step=12,
                       data=bytes(colour_at(t) * 16))
        writer.write(topic, serialize_message(msg), int(1e9 + t * 1e9))
    del writer
    return path


def frames_from(pattern, labels, dt=1.0):
    return [Frame(i * dt, label, c, '', 0.0) for i, (c, label) in enumerate(zip(pattern, labels))]


def test_simulate_matches_node_latch_and_vote():
    # vote_window=2 averages, clear_frames=2 holds the stop through one clean frame
    assert simulate([0, 1, 0, 0, 0], vote_window=1, threshold=0.5, clear_frames=2) == [
        False, True, True, False, False]
    assert simulate([0, 1, 0, 0], vote_window=2, threshold=0.75, clear_frames=1) == [
        False, False, False, False]


def test_score_counts_events_delays_and_false_trips():
    # anomaly 2..4 s; detection at t=3, a false trip at t=6
    frames = frames_from([0, 0, 0, 1, 0, 0, 1, 0], [0, 0, 1, 1, 0, 0, 0, 0])
    states = [False, False, False, True, False, False, True, False]
    m = score(frames, states, [(2.0, 4.0)], sample_hz=1.0)
    assert (m['events'], m['detected'], m['false_trips']) == (1, 1, 1)
    assert m['delays'] == [1.0] and m['releases'] == [0.0]
    assert (m['tp'], m['fp'], m['fn'], m['tn']) == (1, 1, 1, 5)
    assert m['stop_outside_s'] == 1.0


def test_labels_reject_inverted_interval(tmp_path):
    (tmp_path / 'l.csv').write_text('bag,start,end\na,5,2\n')
    with pytest.raises(ValueError):
        load_labels(tmp_path / 'l.csv')


def test_bag_replay_end_to_end(tmp_path):
    bag = write_bag(tmp_path / 'spill', lambda t: BLUE if 4.0 <= t < 6.0 else GREY)
    (tmp_path / 'labels.csv').write_text('bag,start,end\nspill,4.0,6.0\n')
    intervals = load_labels(tmp_path / 'labels.csv')['spill']

    frames = infer_bag(VLMEngine(model=ColourModel()), bag, '/camera/image_raw',
                       sample_hz=2.0, prompts=['Spill?'], intervals=intervals)
    assert len(frames) == 20  # 10 s at 2 Hz out of 100 recorded frames
    assert sum(f.label for f in frames) == 4

    rows = sweep({'spill': (frames, intervals)}, [1, 3], [0.5], [1, 4], sample_hz=2.0)
    best = rows[0]
    assert (best['detected'], best['false_trips']) == (1, 0)
    by_config = {(r['vote_window'], r['clear_frames']): r for r in rows}
    # A bigger vote window delays detection; more clear_frames delays release.
    assert by_config[(3, 1)]['mean_delay_s'] > by_config[(1, 1)]['mean_delay_s']
    assert by_config[(1, 4)]['mean_release_s'] > by_config[(1, 1)]['mean_release_s']
    assert math.isclose(by_config[(1, 1)]['recall'], 1.0)


def test_missing_topic_is_reported(tmp_path):
    bag = write_bag(tmp_path / 'b', lambda t: GREY, seconds=1.0)
    with pytest.raises(ValueError, match='no topic'):
        list(infer_bag(VLMEngine(model=ColourModel()), bag, '/other', 1.0, ['x'], []))


def test_sampling_keeps_average_rate(tmp_path):
    # 10 Hz input sampled at 3 Hz must give ~3 frames per second, not 2.5
    bag = write_bag(tmp_path / 'b', lambda t: GREY, seconds=10.0, hz=10.0)
    frames = infer_bag(VLMEngine(model=ColourModel()), bag, '/camera/image_raw',
                       sample_hz=3.0, prompts=['x'], intervals=[])
    assert len(frames) == 30
