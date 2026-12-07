# Livox foot traffic tracking with ROS 2

Build a static background from a fixed Livox MID-360, subtract it from live scans, and track the remaining person blobs. RViz shows the raw cloud, the background voxels, and the detections.

## Build the workspace

The examples use ROS 2 Humble and a MID-360 configured to publish `sensor_msgs/msg/PointCloud2` on `/livox/lidar`. Install [Livox ROS Driver 2](https://github.com/Livox-SDK/livox_ros_driver2) and source its workspace before building this package.

```bash
source /opt/ros/humble/setup.bash
source ~/ws_livox/install/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-select livox_world_view
source install/setup.bash
```

Run the following commands from the repository root. In each new terminal, source ROS 2 and the relevant workspace setup files.

## Reproduce the blog figures

### Preview and record the background

Start the LiDAR driver in one terminal and leave it running.

```bash
ros2 launch livox_ros_driver2 rviz_MID360_launch.py
```

In a second terminal, open the world-frame preview. The pose below is an example. Set `z` to the sensor height above the floor and set the angles in degrees for your mount.

```bash
ros2 launch livox_world_view view_livox_world.launch.py \
  z:=2.14 pitch:=-60.0 yaw:=180.0
```

For the point-cloud panel, set the RViz `PointCloud2` display on `/livox/lidar` to a **Decay Time** of 10 seconds. This setting controls how long points stay visible in RViz.

Stop the preview with **Ctrl+C**. Keep the room still and empty of people while Phase 1 records. Use the same sensor pose here and in Phase 2.

```bash
ros2 launch livox_world_view phase1_background_modeler.launch.py \
  output_dir:=phase1_background record_seconds:=10.0 voxel_size:=0.05 \
  z:=2.14 pitch:=-60.0 yaw:=180.0 aabb_max_z_m:=10.0
```

Phase 1 transforms and crops the scans in `world_frame`, accumulates the retained points, and saves `background_model.npz` and `phase1_metadata.json`. The launch defaults to 10 cm cells and a 2.5 m upper Z bound. The example uses 5 cm cells and a taller crop for the blog scene.

### Display the background voxels

Wait for the Phase 1 outputs to be saved. Run the visualizer in another terminal.

```bash
python3 scripts/show_background_voxels.py phase1_background/background_model.npz \
  --min-x -0.5 --height-range 0 10 --show-roi --lidar-position 0 0 2.14
```

Open RViz, set **Fixed Frame** to `world_frame`, and add a **MarkerArray** display listening on `/background_voxels`. Floor cells are gray, other cells are colored by height, and the white line shows the ROI footprint. Set `--lidar-position` to the XYZ used for the capture or omit it when the matching static transform is available in TF.

### Run foreground detection and tracking

Stop the Phase 1 launch before starting Phase 2 so the static transform has a single publisher. Keep the LiDAR driver running.

```bash
ros2 launch livox_world_view phase2_full.launch.py \
  background_model_path:=phase1_background/background_model.npz \
  z:=2.14 pitch:=-60.0 yaw:=180.0 aabb_max_z_m:=10.0 \
  use_rviz:=true aws_iot_enabled:=false
```

- `/traffic/foreground_points` shows points that pass background subtraction and the human-height filter.
- `/traffic/person_blobs` shows person cylinders and track markers.
- For the blog overlay, add `--person-alpha 0.25` to the voxel visualizer command, then point the **Person Blobs** display at `/traffic/person_blobs_translucent`. This view adds solid footprints in the cylinder colors.

See the [Phase 2 parameter reference](src/livox_world_view/PHASE2_PARAMETERS.md) for crop bounds, clustering, tracking, and AWS IoT options.

## Plot tracked 2D positions

Launch Phase 2 with `write_tracked_locations_json:=true` to save local detections. Set `clear_tracked_locations_output_dir:=false` to retain existing JSON files across starts. The plot script requires Matplotlib and FFmpeg.

```bash
python3 scripts/plot_out_heatmap.py --input-dir out_tracked_locations
```

The script writes a people-count plot and an accumulated XY video to `out_tracked_locations_plots/`.

## Optional AWS IoT publishing

Set `aws_iot_enabled:=true`, supply `aws_iot_endpoint` for your account, and configure the device certificate, key, and CA paths. The source publishes the latest 2D centroids and track IDs as JSON once per second by default. `iot_publisher_simple.py` is a separate test publisher that accepts an explicit `--endpoint`.

## License

This library is licensed under the MIT-0 License. See the [LICENSE](LICENSE) file.
