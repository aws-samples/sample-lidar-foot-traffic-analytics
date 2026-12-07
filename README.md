# Track foot traffic with a Livox LiDAR and ROS 2

Use a fixed Livox MID-360 to build a background model, detect and track people in live scans, and visualize the results in RViz. The sample runs locally on the edge device. You can also publish timestamped 2D person locations to AWS IoT Core.

## How it works

```mermaid
flowchart LR
    lidar[Livox MID-360] --> driver[ROS 2 Livox driver]
    driver --> phase1[Phase 1 — Capture the static background]
    phase1 --> voxels[Saved voxel model]
    driver --> phase2[Phase 2 — Remove background and track people]
    voxels --> phase2
    driver --> rviz[RViz]
    voxels --> rviz
    phase2 --> rviz
    phase2 -. 2D centroids .-> iot[AWS IoT Core — Optional]
```

Phase 1 combines scans from an empty room into a voxel model. Phase 2 uses that model to remove static surfaces from each incoming scan, then clusters and tracks the remaining person detections.

## Prerequisites

- A Livox MID-360 on a fixed mount and a Linux computer connected to it. The example was developed on an NVIDIA Jetson with Ubuntu 22.04 and ROS 2 Humble.
- ROS 2 Humble with RViz, `rosdep`, and `colcon`.
- A Livox driver workspace configured for your MID-360 to publish `sensor_msgs/msg/PointCloud2` on `/livox/lidar`. [Livox ROS Driver 2](https://github.com/Livox-SDK/livox_ros_driver2)

Use a live LiDAR capture to generate your background model. Run commands from the repository root, and source the ROS and workspace setup files in each terminal that runs a node.

## Local quickstart

### 1. Build the workspace and start the LiDAR

Replace `~/ws_livox` with the path to your built Livox driver workspace.

```bash
source /opt/ros/humble/setup.bash
source ~/ws_livox/install/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-select livox_world_view
source install/setup.bash

ros2 launch livox_ros_driver2 rviz_MID360_launch.py
```

Leave the driver running. In another terminal, `ros2 topic hz /livox/lidar` should report a rate close to 10 Hz with the standard MID-360 launch settings.

### 2. Preview the scene and capture the background

In another terminal, open the world-frame preview. Replace the pose values with those of your mount. Translation is in meters and rotation is in degrees.

```bash
ros2 launch livox_world_view view_livox_world.launch.py \
  z:=2.14 pitch:=-60.0 yaw:=180.0
```

You should see the cloud in `world_frame`. Check that the floor is level and near `z = 0`. For the raw point-cloud figure, set **PointCloud2 → Decay Time** to `10` so RViz keeps points visible for 10 seconds.

Stop the preview with **Ctrl+C**. Keep the room still and empty of people while Phase 1 records. Use the same sensor pose in the preview, Phase 1, and Phase 2.

```bash
ros2 launch livox_world_view phase1_background_modeler.launch.py \
  output_dir:=phase1_background record_seconds:=10.0 voxel_size:=0.05 \
  z:=2.14 pitch:=-60.0 yaw:=180.0 aabb_max_z_m:=10.0
```

Wait for **Phase 1 outputs saved**. Check that `phase1_background/` contains `background_model.npz` and `phase1_metadata.json`. The blog figure uses 5 cm voxels and a taller crop. The launch defaults are 10 cm voxels and a 2.5 m upper Z bound.

### 3. View the voxel model in RViz

Run the visualizer in another terminal. Match `--lidar-position` to the XYZ translation used for your capture. You can also omit it and use the matching transform from TF.

```bash
python3 scripts/show_background_voxels.py phase1_background/background_model.npz \
  --min-x -0.5 --height-range 0 10 --show-roi --lidar-position 0 0 2.14
```

In RViz, set **Fixed Frame** to `world_frame` and add a **MarkerArray** display on `/background_voxels`. You should see gray floor cells, height-colored voxels, a white ROI outline, and a marker at the LiDAR location. The `--min-x` option crops the displayed voxels for the figure.

### 4. Detect and track people

Stop the Phase 1 launch before starting Phase 2 so the static transform has a single publisher. Keep the driver running. Use the same pose and crop as the background capture.

```bash
ros2 launch livox_world_view phase2_full.launch.py \
  background_model_path:=phase1_background/background_model.npz \
  z:=2.14 pitch:=-60.0 yaw:=180.0 aabb_max_z_m:=10.0 \
  use_rviz:=true aws_iot_enabled:=false
```

Walk into the scene. In RViz, `/traffic/foreground_points` should show the points that survive background subtraction and the human-height filter. `/traffic/person_blobs` should show person cylinders and track markers.

For the blog overlay, add `--person-alpha 0.25` to the voxel visualizer command. Add `/background_voxels` to the Phase 2 RViz window and set **Person Blobs → Topic** to `/traffic/person_blobs_translucent`. The overlay includes solid floor footprints that match the cylinder colors.

## Publish 2D locations to AWS IoT Core

For the optional cloud path, create or use an IoT thing with an active device certificate and a policy that allows MQTT connection and publishing to `jetson/data`. Have the account's AWS IoT device data endpoint, device certificate, private key, and Amazon root CA available on the device. [Create AWS IoT resources](https://docs.aws.amazon.com/iot/latest/developerguide/create-iot-resources.html)

Subscribe to `jetson/data` in the AWS IoT console's MQTT test client. [View MQTT messages](https://docs.aws.amazon.com/iot/latest/developerguide/view-mqtt-messages.html)

Stop the local Phase 2 launch and restart it with AWS IoT enabled. Replace the endpoint and paths with your own values.

```bash
ros2 launch livox_world_view phase2_full.launch.py \
  background_model_path:=phase1_background/background_model.npz \
  z:=2.14 pitch:=-60.0 yaw:=180.0 aabb_max_z_m:=10.0 \
  use_rviz:=true aws_iot_enabled:=true \
  aws_iot_endpoint:=your-account-device-data-endpoint \
  aws_iot_cert_path:="$HOME/iot-cert/device-cert.pem" \
  aws_iot_key_path:="$HOME/iot-cert/device-private-key.pem" \
  aws_iot_ca_path:="$HOME/iot-cert/amazon-root-ca-1.pem" \
  aws_iot_topic:=jetson/data
```

The MQTT test client should show one JSON message per second by default once connected. The latest detected positions are published as `[x, y]` pairs in meters with a UTC publish timestamp and track IDs. When no person is detected, both lists are empty.

```json
{
  "timeOfCapture": "2026-01-15T19:30:00.000000Z",
  "centroids": [[1.42, -0.38]],
  "trackedObjects": [{"trackId": 1, "centroid": [1.42, -0.38]}]
}
```

## Plot tracked 2D positions locally

Launch Phase 2 with `write_tracked_locations_json:=true` to save detections. Set `clear_tracked_locations_output_dir:=false` to retain existing JSON files across starts. Install Matplotlib and FFmpeg for plotting and video export.

```bash
python3 scripts/plot_out_heatmap.py --input-dir out_tracked_locations
```

The script writes `people_count_over_time.png` and `accumulated_xy_circles.mp4` to `out_tracked_locations_plots/`.

## Analyze foot traffic and dwell time

`scripts/track_centroids.py` reads centroid stream files downloaded from Amazon S3 (`.gz` files of newline-delimited JSON, one frame per line), assigns track IDs across frames, and reports:

- **Foot traffic:** new visitors per time bin (default 30 minutes), each visitor counted once
- **Dwell time:** time each visitor spends inside the event region of interest (ROI), with a histogram
- **Visualizations (optional):** trajectory plots, event plots, and diagnostics

```bash
python3 scripts/track_centroids.py --input-dir s3_data --make-events --make-plot
```

Outputs are written to `s3_data_plots/`. Run `python3 scripts/track_centroids.py --help` for tracker, ROI, and output options.

## Reference

- [Phase 2 parameters](src/livox_world_view/PHASE2_PARAMETERS.md) covers crop bounds, clustering, tracking, and MQTT settings.
- [Voxel visualizer](scripts/show_background_voxels.py) renders the background model, ROI, LiDAR marker, and person footprints.

## Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This library is licensed under the MIT-0 License. See the [LICENSE](LICENSE) file.
