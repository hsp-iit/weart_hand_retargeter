# WEART haptic controller

## Haptic command recording with LeRobot

`weart_combined_controller` now publishes versioned JSON `std_msgs/String`
events on `/weart/haptic_command`. These capture every SDK force/stop call,
including calls made internally by effect updates, with session/sequence IDs,
monotonic start/end timestamps, force and SDK call status. `sdk_returned` is
not an actuator acknowledgement. Three initial stop commands establish a known
zero state; failures and disconnected sends are marked separately.

The node also serves four-timestamp clock exchanges on
`/weart/haptic_clock/request` and `/weart/haptic_clock/reply`, returning current
state and a replay of missed events (up to 8,192 retained events). The Panda
recorder uses this to align commands to observation times without assuming
synchronized wall clocks, and finishes the alignment before saving episodes.

All events are logged locally to
`~/.local/state/weart/haptics/<session>.jsonl` (`haptic_log_dir` in the YAML).
Keep this log for the complete command sequence, including final stops after
ROS shutdown. LeRobot separately saves its receiver/clock journal and per-frame
force, validity, status, event IDs and integer nanosecond timestamps.

After updating an installed workspace, rebuild and restart the controller:

```bash
pixi run colcon build --packages-select weart_combined_controller --symlink-install
```

No new generated message package is required. Run both PCs on the same ROS
domain. In `lerobot_plugins/lerobot_robot_panda`, use a **new dataset** for the
additional columns:

```bash
pixi run record-panda-xhand --hand-source weart \
    --repo-id TAPTIC/insert_game_object_cylinder_haptics --no-resume --display-data
```

Haptic recording is enabled by default for XHAND; `--no-record-haptics` keeps
the old dataset schema. `--haptic-max-sync-error-ms` defaults to 10 ms. Samples
with missing events, expired synchronization, SDK errors, or uncertain command
boundaries are retained with `observation.haptics.valid=0`.

This repository holds `weart_combined_controller`, a ROS 2 Python node that is the
**sole owner** of the connection to the WEART middleware: it connects, runs the
interactive glove calibration, publishes raw per-finger tracking data, and drives
haptic force feedback from incoming force topics.

Only one process should ever open a WEART middleware session at a time — running
more than one WEART client concurrently (e.g. an old bridge node alongside this
one) leaves the middleware in a state where this node's calibration step will
hang or fail.

## Requirements

- ROS 2 (matching your `weartsdk`/middleware setup)
- WEART middleware and device connected
- Python package `weartsdk`

## Build

```bash
cd ~/weart_hand_retargeter
pixi shell
colcon build --symlink-install
source install/setup.bash
```

`external/` contains LEAP sources and local backups used outside this ROS 2
build. Its `COLCON_IGNORE` file keeps those packages out of colcon discovery;
the LEAP C++ Python extension is built separately.

## Run

```bash
ros2 launch weart_combined_controller weart_combined_controller.launch.py
```

On startup the node connects to the middleware, then prompts:

```
Wear the glove, keep your hand still in the calibration position, then press Enter...
```

After calibration it publishes typed tracking data (`weart_interfaces/msg/WeartFingerState`)
on `/weart/{thumb,index,middle}/state`. During the XHand migration it also
publishes the previous `std_msgs/String` format on `/weart/{thumb,index,middle}/raw`
for the LEAP scripts. The standalone `teleoperation/weart_all_fingers_publisher.py`
publishes both formats as well; run only one WEART publisher at a time.

`WeartFingerState` contains normalized closure and adduction, an
`adduction_valid` flag (true only for the thumb), accelerometer values in g,
gyroscope values in deg/s, and ToF distance in mm with a validity flag. Its
header is stamped with ROS receipt time; `source_timestamp` is the original
WEART SDK timestamp without assuming its unit. Source the workspace's
`install/setup.bash` before running the standalone publisher or XHand scripts.

The combined controller also begins listening for per-finger contact
force on the topics configured in
`weart_combined_controller/config/weart_combined_controller.yaml`
(`geometry_msgs/Vector3`, `z` = compression force).

### XHAND impact feedback

With `tactile_sensor: xhand`, the controller reads continuous pressure from
`/xhand/tactile_normalized` and detects impacts independently on the resultant
xyz vectors from `/xhand/tactile_forces`. Both are published by
`teleoperation/xhand/weart_xhand_direct_retargeter.py`. Do not use the per-taxel
`/xhand/tactile_raw_forces` topic for impact detection.

Impact feedback is enabled by default (`xhand_impact_enabled: true`,
`xhand_impact_mode: force_pulse`). A vector change of at least
`xhand_impact_min_delta: 0.5` and rate of at least
`xhand_impact_min_rate: 20.0` triggers this sequence for the affected finger:

1. Zero force for `xhand_impact_reset_s: 0.02` seconds.
2. Force `xhand_impact_peak: 1.0` for `xhand_impact_duration_s: 0.08` seconds.
3. Restore the latest filtered continuous-pressure command.

Detection precedes normalization and can detect direction changes or impacts
above the normal full scale. Thresholds use SDK force units and units/second;
they need tuning with the actual sensors. The pulse bypasses the ordinary
`xhand_weart_max_force: 0.68` cap and smoothing. A 0.25 s cooldown suppresses
repeated detections; an active pulse cannot be restarted. A nonblocking 5 ms
timer advances the sequence, so durations are nominal and depend on callback
and middleware latency. At the driver's default 20 Hz, impacts shorter than
the 50 ms sampling interval can be missed.

Missing normalized input for 0.5 s cancels feedback. Disconnection cancels a
pending peak; reconnection restores the latest base command, or zero if stale.
Shutdown stops the effects. `xhand_impact_enabled: false` disables detection;
the alternative `vibration` mode uses a texture cue without interrupting pressure.
`/weart/<finger>/force_command` reports SDK-returned commands and
`/weart/<finger>/impact` reports detected vector-change magnitudes; neither
topic acknowledges physical actuator execution. The detailed haptic telemetry
continues recording zero/peak/restore sends and failures.

After changing the source, rebuild and restart the controller:

```bash
pixi run colcon build --packages-select weart_combined_controller --symlink-install
# In the Pixi shell:
source install/setup.bash
ros2 launch weart_combined_controller weart_combined_controller.launch.py
```

## Teleoperation scripts

The `teleoperation/` directory holds standalone experimentation scripts used
during development (synergy mappings, retargeters, viewers). They are not part
of the `weart_combined_controller` package build.

### WiLoR 21-joint → XHand 12-joint bridge

`teleoperation/xhand/wilor_xhand_retargeter.py` maps the 21 MANO joints from
WiLoR to the XHand order: thumb abduction/MCP/IP, index abduction/MCP/PIP+DIP,
then MCP/PIP+DIP for middle, ring and pinky. It subscribes to a flattened
`Float64MultiArray` of 63 values on `/wilor/right_hand/keypoints_3d`, or JSON
UDP packets from the WiLoR RealSense demo on `127.0.0.1:5005`, and publishes
the safe proposal on `/xhand/wilor_joint_positions`:

```bash
pixi run wilor-xhand
```

The same bridge relays WiLoR's unmodified 21×3 MANO keypoints (63 floats) to
`/wilor/right_hand/keypoints_3d`, so they can be inspected with:

```bash
ros2 topic echo /wilor/right_hand/keypoints_3d
```

### Full-geometry IK alternative

`wilor-xhand-ik` is an alternative to `wilor-xhand`, not an additional node.
It loads `xhand_right.urdf` with Pinocchio and solves a bounded inverse
kinematics problem every frame. The objective matches XHand PIP/DIP/tip
landmarks to WiLoR's corresponding landmarks, after rigid palm alignment. It
therefore does not rely on the former per-joint angle heuristics.

Stop `wilor-xhand`, then start this instead:

```bash
pixi run wilor-xhand-ik
```

The URDF is discovered in a sibling `ergocub2-design-hand` checkout or under
`/usr/local/robot/ergocub2-design-hand`. For a different location, set
`XHAND_URDF=/absolute/path/to/xhand_right.urdf` or pass
`--ros-args -p urdf_path:=/absolute/path/to/xhand_right.urdf`.
The Pixi activation script selects this workspace's Python and ROS libraries,
including when RoboStack setup files retain a prefix from a relocated environment.

It publishes the target to `/xhand/wilor_ik_joint_positions` and the landmark
fit RMSE (metres) to `/xhand/wilor_ik_rmse_m`. Use it in the hardware bridge
by replacing the replay topic only after dry-run inspection:

```bash
-p replay_joint_topic:=/xhand/wilor_ik_joint_positions
```

The IK is validated against XHand forward kinematics. It is still essential to
validate `open`, `closed`, and `pinch` with the gesture checker before hardware
motion: WiLoR's monocular hand geometry and the user's hand dimensions differ
from the robot's geometry.

### dex-retargeting alternative

`wilor-xhand-dex` is a third alternative to `wilor-xhand` and `wilor-xhand-ik`,
not an additional node: all three bind the same UDP port. It uses
[dex-retargeting](https://github.com/dexsuite/dex-retargeting) (the AnyTeleop
optimizer) with `teleoperation/xhand/xhand_right/xhand_right.urdf` and
`teleoperation/xhand/xhand_right/dex_retargeting_xhand_right.yml`. After
removing the wrist position and orientation, it matches three kinds of vectors:

- each finger's base → tip vector, rescaled per finger so the robot finger
  curls by the same fraction as the human finger;
- the wrist → thumb tip vector;
- the thumb tip → index and middle tip vectors, which close pinches.

This makes the result independent of the operator's hand size. The solve takes
about 2–4 ms per frame on CPU.

Stop `wilor-xhand`, then start this instead:

```bash
pixi run wilor-xhand-dex
```

It reads the same WiLoR UDP packets and relays them to
`/wilor/right_hand/keypoints_3d`, so `wilor-gesture-check` captures keep
working. The 12-DOF target recorded by the checker still comes from the
`wilor-xhand` mapping. With `-p udp_port:=0` the node reads that topic
instead of UDP. It publishes the target, in XHand SDK order and capped at
90 degrees of flexion like the other bridges, to
`/xhand/wilor_dex_joint_positions`. The hardware bridge subscribes to this
topic when `lerobot_control_mode:=false` (the default):

```bash
pixi run --as-is env RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=10 ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET \
  python teleoperation/xhand/weart_xhand_direct_retargeter.py --ros-args \
  -p enable_hardware:=true \
  -p lerobot_control_mode:=false \
  -p max_speed_rad_s:=1.00
```

Set `enable_hardware:=false` for a dry-run. For LeRobot replay/policy commands,
restart the bridge with `lerobot_control_mode:=true`; it then subscribes only
to `/xhand/replay_joint_positions`. The topic names can be overridden using
`dex_joint_topic` and `replay_joint_topic`, respectively. Both inputs accept
`Float64MultiArray` with 12 joint positions in radians, in XHand SDK order.
Until the first valid command, no joint command is sent; afterwards the bridge
retains the last valid target. Joint limits, low-pass filtering and speed limits
apply in both modes.

The current bridge has no WEART tracking subscriptions and does not publish
`/xhand/weart_joint_positions`. The old `replay_mode` and `external_only_mode`
parameters have been removed; use only `lerobot_control_mode` to select the
command source. If a LeRobot teleoperator previously consumed the WEART
proposal topic, configure it to consume `/xhand/wilor_dex_joint_positions`.
The LeRobot action output still goes to `/xhand/replay_joint_positions`.

Tactile feedback is independent of the joint command source: the bridge reads
XHand sensors and publishes the existing force, raw taxel, normalized force,
and measured joint topics. The existing combined WEART controller can forward
`/xhand/tactile_normalized` to the thimbles. Alternatively, run the dedicated
forwarder on the PC connected to WEART Middleware, using the same ROS domain:

```bash
pixi run --as-is env RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=10 ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET \
  python teleoperation/xhand/xhand_tactile_to_weart_haptics.py
```

Use one WEART force forwarder. Tactile reset via Shift+X and the configured
voice topic remains available. The original bridge is preserved unchanged in
`teleoperation/xhand/weart_xhand_direct_retargeter_old.py`.

#### XHand target/actual Rerun overlay

While the dex bridge and the direct XHand driver are running, start this in a
third terminal:

```bash
pixi run xhand-rerun
```

It overlays the post-filter command sent to XHand (orange,
`/xhand/target_joint_positions`) and EtherCAT feedback (blue,
`/xhand/joint_positions`). The lower plot is `actual - target` in radians for
every joint. This viewer only subscribes to ROS topics; it never opens EtherCAT.
The offset between the two coloured hands and the error traces shows the
execution/tracking delay. On first use, run `pixi install` to install Rerun.

Other parameters: `config_path`, `output_topic`, and `reset_after_s` (0.5).
When the hand is lost for longer than `reset_after_s`, the solver restarts
from scratch. While WiLoR sends nothing, nothing is published, and the driver
holds its last target.

The dependencies (`pytorch`, `nlopt`, `anytree`, `pytransform3d` from
conda-forge; `dex-retargeting` from PyPI) are in `pixi.toml`. A
`dependency-overrides` entry keeps out PyPI's `pin` wheel, so dex-retargeting
uses the conda `pinocchio` instead of installing a second copy.

The pixi `python` has `cap_net_raw,cap_net_admin` for EtherCAT, so the dynamic
loader runs in secure mode and ignores `LD_LIBRARY_PATH`.
`xhand_dex_retargeting.py` therefore preloads the conda MKL libraries before
importing torch. Without that preload, `import torch` fails with
`libmkl_intel_lp64.so.2: cannot open shared object file`.

#### Gesture-consistency check

With WiLoR and `wilor-xhand` running, hold each pose still for three seconds.
The command records the median of all received frames, its geometric features,
and the corresponding 12-DOF XHand target. It never commands EtherCAT.

```bash
pixi run wilor-gesture-check -- capture --label open   --output /tmp/wilor-open.json
pixi run wilor-gesture-check -- capture --label closed --output /tmp/wilor-closed.json
pixi run wilor-gesture-check -- capture --label pinch  --output /tmp/wilor-pinch.json
pixi run wilor-gesture-check -- compare /tmp/wilor-open.json /tmp/wilor-closed.json /tmp/wilor-pinch.json
```

Coherent captures have lower **distal** finger flexions for `open`, higher
distal flexions for `closed`, and a lower
`thumb_index_tip_distance_over_palm` for `pinch`. The distance is normalized
by palm width, so it remains meaningful when the hand is nearer or farther
from the camera. MANO has no metacarpal landmark, so its wrist–MCP–PIP angle is
recorded only as a pose proxy, not as a true MCP flexion.

It does not connect to EtherCAT. To command hardware, run the existing direct
driver as the sole EtherCAT owner with `lerobot_control_mode:=false` and
`dex_joint_topic:=/xhand/wilor_joint_positions`.

Run the complete pipeline in three terminals. First, start the bridge:

```bash
cd ~/users/mfincato/weart_hand_retargeter
pixi run wilor-xhand
```

Then start WiLoR (it detects the right hand and sends its 21 3-D MANO joints):

```bash
cd ~/users/mfincato/WiLoR
pixi run realsense -- --fast
```

Finally start the XHand driver in dry-run. This is the only process allowed to
open EtherCAT; it consumes the retargeted 12-joint target topic.

```bash
cd ~/users/mfincato/weart_hand_retargeter
pixi run python teleoperation/xhand/weart_xhand_direct_retargeter.py --ros-args \
  -p enable_hardware:=false \
  -p lerobot_control_mode:=false \
  -p dex_joint_topic:=/xhand/wilor_joint_positions \
  -p max_speed_rad_s:=0.20
```

Inspect the output before enabling motion:

```bash
ros2 topic echo /xhand/wilor_joint_positions
```

Only after an operator has verified the robot is clear and the dry-run targets
are sensible, relaunch that last command with `enable_hardware:=true`. Keep the
initial `max_speed_rad_s:=0.20` limit and do not start any other XHand driver.

The joint target order is: thumb abduction, thumb MCP, thumb IP, index
abduction, index MCP, index PIP+DIP, middle MCP/PIP+DIP, ring MCP/PIP+DIP,
pinky MCP/PIP+DIP. The mapper applies limits: thumb abduction 0–105°, index
abduction −10–10°, all remaining axes 0–90°.

For the legacy WEART tracking profiles, start the WEART controller once, then
run **one** legacy XHand retargeter. These scripts
subscribe to typed `/weart/{thumb,index,middle}/state` topics and publish the same XHand topics;
running multiple retargeters would make them contend for the hardware connection.

```bash
source /opt/ros/jazzy/setup.bash  # or the ROS 2 environment used by this project
python3 teleoperation/xhand/weart_xhand_direct_retargeter_old.py
```

For small objects, the separate pinch profile uses the XHand index lateral
joint (`q[3]`, range -0.174 to +0.174 rad). Its target moves from
`index_neutral_rad` to `index_pinch_rad` as the smaller of thumb and index
WEART closures moves from `pinch_start` to `pinch_full`. The thumb's WEART
adduction still controls `q[0]` as in the direct profile. Filtering, speed
limits, tactile publishing, and LeRobot/replay modes are inherited. WEART does
not measure index adduction, so `index_pinch_rad` is a calibrated pose, not an
estimate of the operator's index joint angle.

Use `enable_hardware:=false` when calibrating the pinch profile:

```bash
python3 teleoperation/xhand/weart_xhand_precision_pinch_retargeter.py \
  --ros-args -p index_pinch_rad:=0.05 -p enable_hardware:=false
```

Inspect `/xhand/target_joint_positions` (joint order is in
`teleoperation/xhand/weart_xhand_direct_retargeter.py`). Confirm that `q[3]`
returns to neutral with an open hand, stays neutral if only one finger closes,
and changes smoothly when both close. The default `+0.05` rad is only a small
starting value; the sign that brings the index pad toward the thumb must be
checked on the actual right hand. Adjust `index_pinch_rad` within
`[-0.174, 0.174]`, and adjust `pinch_start`/`pinch_full` to match the glove's
usable closure range. Check the thumb adduction direction and fingertip
alignment at the intended object size. Once calibrated, run the same script
with `-p enable_hardware:=true`, initially at a conservative speed, for example
`-p max_speed_rad_s:=0.3`.

A coin is usually a two-finger tip or pad pinch, so thumb-index alignment is a
reasonable first target. A key may need a different contact posture depending
on how it is held; inserting it also requires accurate wrist/arm motion and
controlled contact with the lock. This profile addresses finger placement
only. Tactile force thresholds or closed-loop fingertip position would be
separate additions after checking this basic mapping on the hardware.

### XHand screw-turning profile

The logic is in `weart_xhand_screw_retargeter.py`; `xhand_screw_retargeter.py`
is a small variant with a lower thumb pinch threshold (`0.20` instead of
`0.40`). Run only one of them. Both inherit the direct retargeter's 30 Hz
control timer, filters, speed limits and XHand driver.

The profile has three phases, published on `/xhand/screw_phase`:

1. `ready`: thumb closure at least `grasp_on_thumb_closure` and index closure
   at least `grasp_on_index_min_closure` must persist for `pinch_hold_s`.
2. `monitor`: thumb flexion `q[1]` and `q[2]` is provisionally held at the
   largest closure seen since pinch detection, so the first half of a screw
   stroke cannot open the robot thumb. Move the thumb adduction target `q[0]`
   at least `oscillation_min_excursion_rad` one way and back by the same amount
   within `oscillation_window_s` to enter `twist`. Otherwise the profile
   returns to `ready` while holding the last index adduction target.
3. `twist`: thumb flexion targets `q[1]` and `q[2]` stay at their largest
   saved values even if WEART closure drops. A newly observed, larger thumb
   closure raises the held flexion target.

In initial `ready`, index adduction `q[3]` stays at `0`. If `monitor` times
out, `ready` keeps the last index target; after `twist` or an explicit reset,
the index returns to `0`. From `monitor` onward, one
continuous mapping sends thumb target `q[0] = 0.5` rad to index target
`q[3] = -0.174` rad and `q[0] = 1.8` rad to `q[3] = +0.174` rad. The index
follows thumb movement in either direction during `monitor` and `twist`.
Values outside the thumb interval keep the index at the corresponding joint
limit. The mapping points can be tuned with `thumb_index_min_rad`,
`thumb_index_max_rad`, `index_at_thumb_min_rad`, and
`index_at_thumb_max_rad`.

WEART closure drops during the screw motion do not end `twist`. The profile
returns to `ready` when thumb closure is `<= 0.20` and index closure is
`<= 0.40` for `0.50` s. The default oscillation threshold is `0.12` rad in
each direction within `2.0` s. These thresholds can be adjusted with ROS
parameters.

Both scripts currently default to hardware output enabled. For a dry run:

```bash
python3 teleoperation/xhand/xhand_screw_retargeter.py \
  --ros-args -p enable_hardware:=false
```

Use `ros2 topic echo /xhand/screw_phase` to check detection and inspect
`/xhand/target_joint_positions` for `q[0]`, `q[1]`, `q[2]` and `q[3]`. Check
that `q[3]` stays at zero in initial `ready`, holds its last position after a
`monitor` timeout, and increases with `q[0]` in `monitor` and `twist`. The
index limit is about `[-10°, +10°]`
(`[-0.174, 0.174]` rad).
The held pose can also be cleared explicitly with
`ros2 topic pub --once /xhand/screw_reset std_msgs/msg/Empty '{}'`.
The mapping does not measure object rotation or contact: keeping the thumb
closed on the return stroke could also turn the object backward if the other
contacts do not release.
