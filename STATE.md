# CURRENT CONTEXT & STATE
**Active Milestone:** M14 (Launch Integration Test). M11, the real dataset, is still waiting on data from the user.
**Last Completed Action:** M13, rosbag evaluation, is done.
- `watchtower_vlm/bag_evaluate.py` (`ros2 run watchtower_vlm evaluate_bag <bags...> --labels labels.csv`):
  - `read_frames()` uses `rosbag2_py.SequentialReader`, taking the storage id from `metadata.yaml`, and handles Image or CompressedImage. It samples on a fixed schedule at `--sample-hz` and resyncs after gaps; t is relative to the bag's first image.
  - `infer_bag()` runs `evaluate_many` once per sampled frame, keeping max confidence over prompts. `simulate()` reuses the node's vote deque and `EStopLatch`.
  - `score()` gives per-bag events, detection delay (including inference latency), release lag, false trips, stop_outside_s and the frame confusion matrix. `combine()` aggregates; `sweep()` covers the vote_window × threshold × clear_frames product, sorted by detected desc, false_trips, stop_outside_s, delay.
- Labels CSV: `bag,start,end` in seconds. A label naming a bag that was not given is an error.
- Not simulated: the camera watchdog, model failure and the startup grace period.
- Tests: 45 pass (6 new in `test_bag_evaluate.py`; they write real sqlite3 bags with `rosbag2_py.SequentialWriter`).
- Live replay of a synthetic 20 s bag (puddle 6–12 s, transformers, 3 Hz): every configuration caught the event with 0 false trips. Delay 0.17 s at vote_window 1 and 0.56 s at vote_window 3. Release 0.17 s at clear_frames 1 and 0.86 s at clear_frames 3.
**Current Blockers:** No real recorded bags or labelled frames (M11). All tuning numbers so far are synthetic.
**Next Immediate Step:** M14. Add a `launch_testing` test (needs `launch_testing`/`launch_testing_ros`, available in Humble) that launches `watchtower.launch.py`, or a test launch with a fake-engine entry point so no model is loaded. Check that `/watchtower/e_stop`, `~/status`, `/diagnostics` and `~/reset` exist, that parameters load from the YAML, and that fail-safe triggers when the model can't load (e.g. backend llamacpp with a nonexistent gguf_file).
