# Palm position from the WEART IMU (double integration) — feasibility tests

Goal: decide, **without the robot**, whether integrating twice the WEART glove
IMU gives a palm position good enough to drive a robot arm end effector, and
which correction makes it usable.

Everything runs in the pixi environment (numpy, scipy, matplotlib) and
never commands a robot:

```bash
cd imu_palm_odometry
pixi run python simulate_drift.py                       # 1. simulation, no hardware
pixi run python live_palm_tracker.py                    # 2. live on the glove, real-time plot
pixi run python record_weart_imu.py                     # 3. guided recordings of the glove
pixi run python analyze_recording.py results/rec_*.csv  # 4. analyze them, measure the sensor
pixi run python simulate_drift.py --params results/rec_..._palm_imu_params.json --scenario all
```

Figures are saved as PNG into `results/…`; add `--show` to open windows and
`--animate` for a 3D GIF of the first run.

## Files

| File | What it does |
|---|---|
| `imu_model.py` | Ground-truth palm trajectories (minimum-jerk movements + hand sway / tremor) and a MEMS IMU error model: noise, turn-on bias, bias random walk, scale factor, axis misalignment, quantization, timestamp resolution / jitter, dropped samples. Presets `ideal`, `calibrated`, `typical`, `poor`. |
| `strapdown.py` | The estimators (all causal, i.e. usable in real time): `naive`, `damped`, `zupt`, `ekf`, plus startup alignment and a stillness detector. |
| `simulate_drift.py` | Monte Carlo: error vs time, time to exceed a tolerance, per-movement error, error budget (`--budget`), scenario overview (`--scenario all`). |
| `live_palm_tracker.py` | Real-time test on the glove: runs all estimators live, 3D + per-axis plots, a virtual robot target in clutch mode, saves the raw data. `--replay` replays a CSV. |
| `arm_chain.py` | Two-IMU arm chain (case B): per-IMU orientation filter, two-pose calibration, shoulder → elbow → wrist kinematics. |
| `simulate_arm.py` | Monte Carlo test of the arm chain: IMU errors, calibration-pose precision, segment-length error, shoulder motion. |
| `live_arm_tracker.py` | Live test with two gloves (right on the forearm, left on the upper arm): 3D arm, wrist position, guided calibration, replay. |
| `weart_stream.py` | WEART SDK connection and CSV replay as sample streams, shared helpers. |
| `record_weart_imu.py` | Records raw accelerometer + gyroscope of the palm (and/or thimbles) via the WEART SDK into a CSV. Stop `weart_combined_controller` first (one WEART client at a time). |
| `analyze_recording.py` | Rate / jitter / drops, noise and bias (Allan deviation), gyro axis-convention check, runs the estimators on the real data, writes a JSON error model for the simulator. |
| `plotting.py` | Figures. |

## The estimators

All four are streaming objects (`PalmEstimator.update`, one sample at a
time). The simulation, the offline analysis and the live tracker run the
very same code, so a live session replayed offline gives identical results.

* **naive**: rotate the accelerometer into the world frame with the gyro
  orientation, remove gravity, integrate twice. Only the startup alignment
  (3 s still: level from gravity, gyro bias from the mean) is applied.
* **damped**: naive + velocity leak (`v *= exp(-dt/τ)`). Bounds velocity
  drift, but also shrinks slow real motions.
* **zupt**: zero-velocity updates. When the hand is detected still, velocity is
  set to 0, roll/pitch are re-levelled from gravity and the gyro bias is
  re-estimated.
* **ekf**: 15-state error-state Kalman filter (position, velocity, attitude,
  accelerometer bias, gyro bias). When the hand is still it is corrected with
  zero velocity, zero angular rate and gravity. Because it estimates the
  biases, it also corrects the position accumulated during the movement.

## Scenarios (`--scenario`)

| name | motion |
|---|---|
| `static` | hand still for the whole time: pure drift |
| `reach` | 30 cm reach out / hold 1.5 s / back / hold, with wrist rotation |
| `pick_place` | random targets in a 40×40×25 cm workspace, ±35–45° wrist rotations, 0.4–2 s pauses |
| `slow` | 15 cm drags at ~3 cm/s with pauses (worst case for stillness detection) |
| `continuous` | figure-eight with wrist rotation, never stops |

## What the simulation says (100 Hz, 20 runs × 60 s, assumed sensor specs)

Median position error after 10 s of tracking; the per-stroke column is the
error of one single movement (relevant for clutch control, see below).

| scenario | IMU | naive | damped | zupt | ekf | ekf per stroke |
|---|---|---|---|---|---|---|
| static | typical | 41 cm | 9 cm | 0.1 cm | 0.2 cm | – |
| reach | typical | 3.3 m | 59 cm | 10 cm | **2.0 cm** | 1.2 cm (4 %) |
| reach | calibrated | 79 cm | 14 cm | 2.2 cm | **0.8 cm** | 0.5 cm (2 %) |
| pick_place | typical | 5.0 m | 1.0 m | 13 cm | **10 cm** | 5.3 cm (26 %) |
| pick_place | calibrated | 98 cm | 23 cm | 4.5 cm | **1.8 cm** | 1.1 cm (5 %) |
| slow | either | 41 cm | 9 cm | 4.7 cm | 3.2 cm | 15 cm (100 %, movement lost) |
| continuous | calibrated | 47 cm | 10 cm | 5 m | 1.1 m | – |

Takeaways:

1. **Pure double integration is unusable.** It exceeds 2 cm after 1–3.5 s
   and reaches metres within 30 s, even with a calibrated sensor. Error grows
   with t² (accelerometer bias) to t³ (gyro bias → tilt → gravity leak).
2. **It can work if the hand stops often.** ZUPT + EKF stays at about 1–2 cm
   over a minute when movements are separated by short pauses (≥ 0.5 s),
   *provided the accelerometer is calibrated* (bias and scale). The budget
   (`--budget`) shows that accelerometer bias/scale and gyro
   scale/misalignment dominate; noise matters much less.
3. **Where it breaks, whatever the filter**: slow movements (an IMU cannot
   tell constant velocity from stillness, so the movement is lost) and long
   continuous motion without pauses (no velocity reference at all).

These numbers use assumed datasheet-like specs. **Measure the real glove**
(below) and re-run with `--params`.

## Two gloves: arm chain (case B)

Double integration of one IMU drifts too fast, so this approach uses only
orientations: wrist = shoulder + L_upper_arm · x_upper_arm + L_forearm · x_forearm.

* **Right glove**: palm module on top of the forearm, 2–3 cm above the
  wrist crease (bending the wrist must not move it).
* **Left glove**: palm module on the outer side of the upper arm, 3–6 cm
  above the bony bump of the elbow (lateral epicondyle), where the bone is
  close to the skin. Not on the biceps, the triceps belly or the deltoid:
  their shape changes with elbow and shoulder motion and tilts the module.
  Strap it flat and tight so it cannot slide or rotate; recalibrate after
  re-strapping. Tape the plugged-in fingertip next to it.
* **Shoulder** = fixed point: sit with the back against the backrest.

```bash
pixi run python simulate_arm.py --params results/analysis/<session>_palm_imu_params.json
pixi run python live_arm_tracker.py --upper-arm-cm 30 --forearm-cm 26
pixi run python live_arm_tracker.py --replay results/arm_live_<time>.csv
```

The left glove does not need its fingertips: only the palm module streams
data here. All glove tools take `--start-mode` (default `auto`):

| mode | sent to the middleware | fingertips needed |
|---|---|---|
| `basic` | `StartFromClient` without a tracking type (no finger tracking) | no |
| `raw` | no start command, only `RAW_DATA_ON` | no |
| `hand` | SDK default `StartFromClient:…:TrackType1` (finger tracking) | yes |
| `auto` | tries `basic`, `raw`, `hand` until every sensor streams | |

At connection the tools print the middleware status and, per glove, which
fingertips the middleware sees, so its errors are visible in the terminal.
`--calibrate` (WEART finger calibration) works only with `hand`.

Measure the lengths joint centre to joint centre (shoulder to elbow, elbow to
wrist). In the window:

1. Arm hanging straight down beside the chair (not touching an armrest),
   elbow straight, relaxed, still: alignment and pose "down" are captured
   automatically (~4 s).
2. Raise the arm straight forward to shoulder height, palm down, then press
   `2` once and hold still. The capture waits until both segments are still
   for 1 s, and is rejected if a segment is more than 20° from horizontal.
3. Move. Every 1–2 minutes hold pose 2 again and press `h` (heading reset).

Keys: `2` pose forward, `h` heading reset, `d` pose down again, `r` restart,
`q` quit. The raw data of both gloves and the key presses are saved, so a
replay reproduces the session exactly.

### Publish to the Panda recorder on another computer

The WEART computer owns the SDK connection and performs the calibration above.
From the root of this repository, start the live tracker with ROS publishing:

```bash
pixi run env ROS_DOMAIN_ID=10 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET \
  python imu_palm_odometry/live_arm_tracker.py --ros-publish
```

On the Panda computer, start the Panda bringup on that same ROS graph, then run
`pixi run record-panda-weart-imu` in the Panda plugin for a dry run. Complete
calibration and use `2`, `h`, `d`, and `r` in the tracker window; use `z` in
the Panda recorder to latch the current pose. Once the frame rotation has been
measured, the recorder's `--help` describes its hardware and dataset options.

Both machines must use a reachable ROS 2 DDS network and the same domain;
their DDS interface, multicast or static-peer settings must suit the actual
network. The Panda task sources `/home/panda-admin/setup_xhandweart.sh`, so
check its interface and peer address. Pixi activation may override ROS settings;
the command above sets them inside `pixi run` deliberately. The modified tracker
file must be present on the WEART computer as well.

The default `/weart/arm_state` topic (`std_msgs/msg/String`) contains one JSON
object per view update: version, session, sequence, calibration epoch, ready,
stage, source freshness and, when ready, `position_m` and `rotation` (a 3x3
forearm-to-arm-world matrix). The publisher and subscriber use best-effort,
depth-one QoS. Stale IMU data resets calibration; stopping the GUI or losing the
ROS stream makes the recorder disengage. The tracker refuses to publish CSV
replay as live robot input. Override the topic with `--ros-topic` on the tracker
and `--arm-topic` on the recorder.

Simulated with the noise measured on the G1 palm IMU (5-min sessions):
about 3 cm in the first minute with calibration poses held within 2°,
about 6 cm with poses within 5°, growing ~0.8 cm/min from heading drift
(reset with `h`). Shoulder motion adds directly (4 cm shift → +1–2 cm).
How precisely the two calibration poses are held is the largest error source.

### Three IMUs: second upper-arm IMU from a left fingertip

`live_arm_tracker_dual.py` is `live_arm_tracker.py` (same keys, calibration,
ROS publishing, replay) plus one left-glove fingertip strapped on the
back/opposite side of the upper arm, at about the same height as the left
palm module. Its exact position around the arm does not matter: each IMU is
calibrated separately by the two poses.

```bash
pixi run python live_arm_tracker_dual.py --upper-arm-cm 30 --forearm-cm 26 --back-point thumb
pixi run python live_arm_tracker_dual.py --replay results/arm_dual_live_<time>.csv --upper-arm-fusion back
```

* `--back-point`: which left fingertip is plugged in (thumb, index, middle).
* `--upper-arm-fusion`: `mean` (default) averages the two upper-arm IMUs,
  `palm` / `back` uses only one. Replay a session with each to compare.
* The status line shows how far each upper-arm IMU points below horizontal
  and how much the two disagree; the 3D view draws the upper arm as each IMU
  sees it (thin orange = palm module, green = fingertip). Both are on the
  same bone, so a large disagreement means a module moves on the soft
  tissue. In simulation, a palm module tilting up to 30° with elbow flexion
  gave 16° median disagreement and 8.2 cm wrist error with `palm`, 4.0 cm with
  `mean` and 0.95 cm with `back` (clean modules: ~0.8 cm, 1–2° disagreement).

## Live test on the glove

Stop `weart_combined_controller` first: only one WEART client can be connected.

```bash
pixi run python live_palm_tracker.py                  # right hand, palm IMU
pixi run python live_palm_tracker.py --point index    # if the palm IMU is not streamed
```

1. Rest the hand still and press Enter. The first 3 s align the IMU
   ("KEEP STILL" banner).
2. Move. Watch how far each estimator drifts. The grey bar under the x/y/z
   plots shows when the hand is detected still: ZUPT and EKF can only
   correct during those moments, so pause briefly between movements.
3. Press `c` to engage the clutch. The black star is the end-effector command
   a robot would receive (driven by `--drive`, default `ekf`). Press `c`
   again to release it, reposition your hand, and engage again.
4. `z` zeroes the origin, `r` re-aligns (keep still), `q` quits.

On exit the raw samples are saved to `results/live_<time>.csv`. Then:

```bash
pixi run python analyze_recording.py results/live_<time>.csv --static-s 3 --return-to-start
pixi run python live_palm_tracker.py --replay results/live_<time>.csv
```

Quick checks to run live:

* **Hand still on the table for 30 s**: naive shows the raw drift; zupt and ekf
  should stay at about 0.
* **Touch a marked spot, move around with pauses, come back to the spot**:
  the final distance from the origin is the error.
* **Slide along a ruler by 30 cm, stop**: compare the displayed displacement.
* **First rotate the wrist in place**: if the position jumps wildly, the gyro
  axis convention is probably wrong. Record with `record_weart_imu.py`, run
  `analyze_recording.py --check-axes`, then pass `--gyro-axes=...` to the
  tracker.
* With a 10-min static recording analyzed, pass
  `--params results/..._imu_params.json` so the EKF uses the measured noise.

## Measuring the real glove

Do not run with `weart_combined_controller` at the same time.

```bash
# a) First check that the palm IMU is streamed at all, and its rate
pixi run python record_weart_imu.py --points palm,index --duration 20
#    If 'palm' gets no samples, the middleware does not expose it. The thimble IMU
#    (--points index) is the same kind of sensor and still gives a valid drift test
#    if the finger is kept rigid.

# b) Sensor characterization: 10 min on the table, untouched
pixi run python record_weart_imu.py --static-s 600 --duration 600 --out results/static_10min.csv
pixi run python analyze_recording.py results/static_10min.csv
#    -> Allan deviation, noise/bias, *_imu_params.json, and the pure static drift

# c) Axis convention (do this before trusting any integration)
#    10 s still, then slow wrist rotations about all three axes keeping the palm in place
pixi run python record_weart_imu.py --duration 40 --out results/axes.csv
pixi run python analyze_recording.py results/axes.csv --check-axes
#    -> if it suggests e.g. --gyro-axes=y,-x,z, pass that to every later analysis

# d) Return-to-start: 10 s still, then reach/pick movements with pauses, finish
#    exactly on the starting spot (mark it on the table)
pixi run python record_weart_imu.py --duration 60 --out results/return.csv
pixi run python analyze_recording.py results/return.csv --return-to-start --show

# e) Known displacement: slide the hand 30 cm along a ruler, stop, hold
pixi run python analyze_recording.py results/ruler.csv --known-displacement-cm 30
```

Things that matter on the real device and that the analysis reports:
sample rate (lower rate means more integration error), dropped samples
(wireless link), timestamp unit and jitter, accelerometer resolution, and
`|acc|` while still (should be 1.000 g; a deviation reveals scale/bias error,
which is the dominant term).

## If it is "almost" good enough

* **Clutch / relative control**: drive the arm with the *displacement of each
  movement* and let the operator re-index (button, voice, or a pinch gesture
  detected by the glove) between movements. Error then does not accumulate
  across strokes: what matters is the per-stroke column and `stroke_error.png`.
  The operator also closes the loop visually, which absorbs slow drift.
* **Calibrate the accelerometer** (6-pose bias/scale calibration): in the
  simulation it is the largest single gain after ZUPT.
* **Velocity-mode teleoperation**: map the IMU velocity, with a dead-band, to
  an end-effector velocity instead of an absolute position.
* **Use the IMU for orientation only** (gyro + gravity is stable in roll/pitch)
  and get position from another source: a camera with an ArUco/AprilTag on the
  glove, a Vive tracker, a Quest/Leap/RealSense hand tracker, or UWB. A
  low-rate absolute fix (10–30 Hz) fused in the same EKF would remove the drift
  and keep the IMU's low latency. The EKF in `strapdown.py` only needs one more
  measurement update for this.
* Robot-side safety limits (workspace box, maximum speed) are required anyway
  with an IMU-only estimate.

## Notes

* **WEART SDK receive bug**: `WeArtClient` parses each 4096-byte TCP read on
  its own, so messages cut at a read boundary are lost, and a cut CSV
  fragment raises `IndexError` in its receive thread, which stops all data
  (more likely with two gloves). `WeartImuStream` replaces that loop with a
  buffered one that keeps partial messages and skips unparsable ones.
* **Empty samples**: the middleware occasionally sends a raw sample whose
  accelerometer is exactly (0, 0, 0) with a fixed gyro value (~1 per minute
  per glove). It is a placeholder, not a sensor fault: `WeartImuStream` and
  the arm tracker drop it (`is_dummy_sample`) instead of resetting the
  calibration. The status line shows how many were dropped.
* **WEART timestamps**: the G1 palm IMU streams ~94 Hz in packets of 3
  samples every ~32 ms, but the SDK stamps them base, +20, +40 ms, so the
  timestamps overlap and go backwards. Integrating with them (or with the
  bursty arrival time) produces garbage. All tools therefore rebuild time as a
  uniform grid at the measured rate (`SampleClock` in `weart_stream.py`,
  `--time-source uniform`, the default).
* Measured on the G1 palm IMU (Oct 2026): |acc| at rest ≈ 1.027 g (≈ 3 %
  scale/bias error, so calibrate the accelerometer), gyro noise 0.15–0.5 dps,
  resolution 0.12 mg / 0.07 dps, gyro axes consistent with the accelerometer.

* World frame: z up, yaw = 0 at the start. Only relative motion is observable;
  the startup alignment requires the hand to be still.
* The `ideal` preset shows the numerical integration floor (≈ 0.4 cm after
  10 s at 100 Hz; it scales with 1/rate²).
* `--sway-mm` sets the involuntary hand motion during holds; raising it makes
  stillness detection harder. Detector thresholds are in `EstimatorConfig`.
