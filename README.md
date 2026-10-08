# WEART haptic controller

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

## Teleoperation scripts

The `teleoperation/` directory holds standalone experimentation scripts used
during development (synergy mappings, retargeters, viewers). They are not part
of the `weart_combined_controller` package build.

### XHand retargeting profiles

Start the WEART controller once, then run **one** XHand retargeter. The scripts
subscribe to typed `/weart/{thumb,index,middle}/state` topics and publish the same XHand topics;
running multiple retargeters would make them contend for the hardware connection.

```bash
source /opt/ros/jazzy/setup.bash  # or the ROS 2 environment used by this project
python3 teleoperation/xhand/weart_xhand_direct_retargeter.py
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
