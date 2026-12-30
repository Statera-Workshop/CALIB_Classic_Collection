# CALIB_Classic_Collection

Classic sensor calibration and object pose: 7 algorithms in one repository, one file per algorithm, all with the same layout. Part of the Physical AI
Spider Grid (PAI-SG) of the Statera Working Group.

| | |
|---|---|
| Learning paradigm | non_learning |
| Function families | M02 sensor alignment, M01 object pose |
| Software nodes | E01, E02, E03, E05, E11, E13 (where the output is used) |
| Check level | **S, first-pass check** on small simulated problems. It is not a benchmark, not a performance claim and not evidence for a real robot. |

## Results

Seed 777. "Seeds" counts how many of the seeds 777-781 pass; every seed is a new problem set. An algorithm passes when it
beats the simple reference named in its file and meets the extra condition in `check()`.

<!-- results:begin -->
| Algorithm | Type | Function | SW nodes | Metric | Value | Reference | Verdict | Seeds |
|---|---|---|---|---|---:|---:|---|---|
| [Camera calibration (Zhang)](algorithms/camera_zhang.py) | algorithm | `state_spatial.sensor_alignment_fusion` | E02 E03 E05 | focal length error (%) (lower is better) | 0.01039 | 35.2 | pass | 5/5 |
| [Hand-eye calibration (Tsai-Lenz)](algorithms/hand_eye_tsai.py) | algorithm | `state_spatial.sensor_alignment_fusion` | E05 E13 | translation error (mm) (lower is better) | 0.2795 | 20 | pass | 5/5 |
| [IMU Allan variance](algorithms/imu_allan_variance.py) | algorithm | `state_spatial.state_estimation` | E01 | relative error of the angle random walk (lower is better) | 0.01073 | 0.02673 | pass | 5/5 |
| [LiDAR-camera plane calibration](algorithms/lidar_camera_plane.py) | algorithm | `state_spatial.sensor_alignment_fusion` | E02 E03 | translation error (mm) (lower is better) | 5.297 | 136.1 | pass | 5/5 |
| [AprilTag](algorithms/marker_apriltag.py) | algorithm | `state_spatial.sensor_alignment_fusion` | E02 E05 | detection rate with the correct id (higher is better) | 0.9333 | 0.001704 | pass | 5/5 |
| [PnP with RANSAC](algorithms/pnp_ransac.py) | algorithm | `perception.pose_keypoint` | E05 E02 | poses within 2 cm and 3 deg (higher is better) | 1 | 0 | pass | 5/5 |
| [Point pair features (PPF)](algorithms/ppf_object_pose.py) | algorithm | `perception.pose_keypoint` | E05 E11 | poses within 1 cm and 5 deg (higher is better) | 1 | 0 | pass | 5/5 |
<!-- results:end -->

Details of every run: `results/NAME.json`. The same table for scripts: `catalog.csv`.

## Use

```bash
pip install -r requirements.txt   # Python 3.10 or newer
python run.py --list          # algorithms, function, software nodes
python run.py --algo camera_zhang
python run.py --all --repeats 4
```

Copy the file of one algorithm together with `classic_kit.py`, and the files it imports, into your project. `bench.py` holds only the simulated
problems of the checks and small shared helpers.

## Layout

| Path | Content |
|---|---|
| `algorithms/NAME.py` | the algorithm, `INFO` (type, family, paper, function, nodes, inputs, outputs, origin, limits) and `check(seed)` |
| `algorithms/bench.py` | simulated robots, sensors and maps |
| `classic_kit.py`, `run.py` | shared helpers and runner, identical in all eight collections |
| `library_check.py`, `library_check.csv` | comparison with standard libraries; packages in `requirements-check.txt` |
| `catalog.csv`, `results/` | written by `python run.py --all --write` |
| `origin.csv` | algorithms that existed as single repositories, with the original result |

## Origin

4 of the 7 algorithms come from single repositories of this organisation, which stay online with their first results.
On the original problem set 1 give the same value and 2 a value within 20 %; for 1 the original check used other data or packages, so the numbers cannot be compared. See `origin.csv`.

## Comparison with standard libraries

Same input, this code against the package. It shows that the calculation is right on these inputs, not how well the method works.

| Code | Package | Compared quantity | Largest difference | Result |
|---|---|---|---:|---|
| `hand_eye_tsai` | opencv-contrib-python 4.10.0.84 | translation (mm) | 8.18e-02 | agree |
| `imu_allan_variance` | allantools 2024.6 | relative Allan deviation | 8.10e-15 | agree |
| `marker_apriltag` | pupil-apriltags 1.0.4.post11 | corner position (px) | 4.51e-01 | agree |

The other algorithms have no library comparison yet.

## Before use on a robot

Read `limits` in the file of the algorithm. The code has no real-time guarantee, no input checks and no safety function.

## Licence

MIT (see `LICENSE`). OpenCV is installed separately and has its own licence (Apache 2.0).
