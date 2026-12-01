# CURRENT CONTEXT & STATE
**Active Milestone:** M11 (Real-World Dataset). It is blocked on data from the user. Every other milestone (M1–M10, M12–M14) is complete.
**Last Completed Action:** M14, the launch integration test, is done.
- `test/test_launch.py` (launch_testing, collected by pytest as one item): includes the installed `watchtower.launch.py` with `model_path:=/nonexistent/moondream` and `confidence_threshold:=0.7`, with `HF_HUB_OFFLINE=1` set so it fails in about 2 s and never uses the network. It checks:
  - parameters from YAML (clear_frames 3) and from launch args;
  - while frames are published: status `model_failed`, E-Stop true, and diagnostics ERROR "VLM failed to load";
  - `~/reset` refused;
  - a clean exit code (0/-2/-15).
- Mutation-checked: disabling the fail-safe in the node makes the launch test fail.
- Test deps `launch_testing` and `launch_testing_ros` were added to package.xml.
- Tests: 46 pass (the launch test counts as one; `launch_test` shows 3 + 1 shutdown).
**Current Blockers:** M11 needs real labelled frames (anomaly/ and normal/) or recorded bags with a `bag,start,end` labels CSV, from the target robot or a public dataset.
**Next Immediate Step:** When data arrives:
  1. Run `evaluate` on the frames to compare prompts and backend (transformers vs llamacpp Q4_K_M).
  2. Run `evaluate_bag` on the bags at the node's real inference_hz to choose `vote_window` and `clear_frames`.
  3. Commit the chosen defaults to `config/watchtower.yaml` with the evidence in the README.
