# Phase 2 Parameters

This reference covers Phase 2 launch arguments, ROS node parameters, and the offline plot script. Use `ros2 launch livox_world_view phase2_full.launch.py --show-args` to list the arguments exposed by the launch.

## Topics And Frames

| Parameter | Default | Brief definition |
| --- | ---: | --- |
| `pointcloud_topic` | `/livox/lidar` | Input Livox `PointCloud2` topic. |
| `background_model_path` | `phase1_background/background_model.npz` | Phase 1 background model file used for foreground extraction. |
| `aabb_filtered_cloud_topic` | `/traffic/aabb_filtered_points` | World-frame point cloud after only the AABB filter. |
| `publish_aabb_filtered_cloud` | `false` | Enables publishing the AABB-filtered point cloud. |
| `foreground_cloud_topic` | `/traffic/foreground_points` | Output foreground point cloud topic. |
| `person_blobs_topic` | `/traffic/person_blobs` | MarkerArray for detected person blobs and tracking annotations. |
| `all_tracked_people_markers_topic` | `/traffic/all_tracked_people_markers` | MarkerArray showing the confirmed detections with public track IDs. |
| `output_frame_id` | `world_frame` | Full launch argument for the output frame. The corresponding node parameter is `frame_id`. |
| `fixed_frame_id` | `world_frame` | Launch-only fixed/world frame for TF and RViz. |
| `lidar_frame_id` | `livox_frame` | Launch-only LiDAR frame name used by static TF. |

## Publishing And Output

| Parameter | Default | Brief definition |
| --- | ---: | --- |
| `write_tracked_locations_json` | `false` | Writes one local JSON file per scan with confirmed detections. AWS IoT publishing is configured separately. |
| `tracked_locations_output_dir` | `out_tracked_locations` | Directory where per-timestamp tracked-person JSON files are written. |
| `clear_tracked_locations_output_dir` | `true` | Clears `tracked_locations_output_dir` when disk JSON output is enabled and the node starts. |
| `publish_person_blobs` | `true` | Publishes RViz markers for blobs/tracks/debug visualization. |
| `use_rviz` | `false` | Launch-only option to start RViz. |

## AWS IoT Publishing

| Parameter | Default | Brief definition |
| --- | ---: | --- |
| `aws_iot_enabled` | `false` | Connects to AWS IoT Core and publishes centroid JSON messages when enabled. |
| `aws_iot_endpoint` | `empty` | Set this to the device data endpoint for your AWS account when enabling AWS IoT. |
| `aws_iot_cert_path` | `~/iot-cert/device-cert.pem` | Device certificate path. |
| `aws_iot_key_path` | `~/iot-cert/device-private-key.pem` | Device private key path. |
| `aws_iot_ca_path` | `~/iot-cert/amazon-root-ca-1.pem` | Amazon root CA path. |
| `aws_iot_client_id` | empty | MQTT client ID. Empty generates a `jetson-nano-xxxxxxxx` ID. |
| `aws_iot_topic` | `jetson/data` | MQTT topic used for AWS IoT publish. |
| `aws_iot_qos` | `1` | MQTT QoS for AWS IoT publish. |
| `aws_iot_publish_interval_sec` | `1.0` | Period in seconds for publishing the latest tracked centroid list. |

When no confirmed person is detected, AWS IoT still receives a heartbeat in
the normal payload format with an empty centroid list and empty tracked-object
list:

```json
{"timeOfCapture":"2026-06-09T20:00:00Z","centroids":[],"trackedObjects":[]}
```

Heartbeat publishing uses a ROS timer and requires an active AWS IoT
connection. Empty tracked-location JSON files are not written to disk.

## Map And Foreground Filtering

| Parameter | Default | Brief definition |
| --- | ---: | --- |
| `map_resolution` | `0.20` | Minimum size/safety value used for blob marker dimensions and oval-fit target clamping. |
| `min_height` | `0.30` | Minimum signed distance from the calibrated plane kept before clustering. |
| `max_height` | `2.00` | Maximum signed distance from the calibrated plane kept before clustering. |
| `min_human_height_m` | `0.30` | Legacy alias for `min_height` when `min_height` is left at its default. |
| `max_human_height_m` | `2.00` | Legacy alias for `max_height` when `max_height` is left at its default. |
| `background_distance_threshold_m` | `0.30` | Points at or within this distance of the nearest background representative are removed. |
| `aabb_min_x_m` | `-inf` | Exclusive minimum world-frame x kept by the initial AABB filter. |
| `aabb_max_x_m` | `8.0` | Exclusive maximum world-frame x kept by the initial AABB filter. |
| `aabb_min_y_m` | `-8.0` | Exclusive minimum world-frame y kept by the initial AABB filter. |
| `aabb_max_y_m` | `8.0` | Exclusive maximum world-frame y kept by the initial AABB filter. |
| `aabb_min_z_m` | `-0.5` | Exclusive minimum world-frame z kept by the initial AABB filter. |
| `aabb_max_z_m` | `2.5` | Exclusive maximum world-frame z kept by the initial AABB filter. |
| `max_points_per_frame` | `50000` | Maximum point count sampled from each incoming frame. |
| `random_seed` | `11` | Seed used for random sampling and KMeans repeatability. |

The AABB filter runs immediately after TF conversion to `frame_id`, before
background subtraction and plane-relative human filtering. Phase 1 uses the
same six parameters so the saved background model covers the same world volume.
Phase 2 publishes the complete AABB result before point-count sampling on
`aabb_filtered_cloud_topic` when `publish_aabb_filtered_cloud` is true. The
tracking start gate also uses `tracking_start_min_x_m` to restrict track creation and association.

## First-Pass Clustering

| Parameter | Default | Brief definition |
| --- | ---: | --- |
| `blob_cluster_eps_m` | `0.18` | DBSCAN neighborhood radius in meters for the first clustering pass. Smaller values split close objects more aggressively. |
| `blob_cluster_min_samples` | `7` | DBSCAN minimum neighbors for a core point. Higher values reject sparse bridges/noise more strongly. |
| `expected_human_width` | `1.2` | First-pass major-axis size that triggers split logic when exceeded. Split logic also triggers if max blob axis limits are exceeded. |
| `second_pass_eps` | `0.12` | DBSCAN neighborhood radius used inside an oversized first-pass cluster. |

## KMeans / Oval Split

| Parameter | Default | Brief definition |
| --- | ---: | --- |
| `enable_oval_fit_split` | `true` | Enables KMeans split attempts before second-pass DBSCAN. |
| `oval_fit_target_major_axis_m` | `0.70` | Target major-axis size used by the oval-fit score. |
| `oval_fit_target_minor_axis_m` | `0.50` | Target minor-axis size used by the oval-fit score. |
| `oval_fit_cluster_count_penalty` | `0.01` | Extra score penalty per KMeans cluster; lower values make multi-person splits easier to accept. |
| `oval_fit_max_people` | `5` | Maximum number of people/splits KMeans will try inside one oversized cluster. |

KMeans accepts a split only when its score is better than the original unsplit
cluster score:

```python
score = average_oval_fit_score + oval_fit_cluster_count_penalty * candidate_count
accept = score < original_score
```

## Person Blob Filters

| Parameter | Default | Brief definition |
| --- | ---: | --- |
| `person_blob_min_points` | `10` | Minimum number of points required for a candidate blob. |
| `person_blob_min_height_m` | `0.30` | Minimum height span of points inside a candidate blob. Height is plane-normal distance span, not raw world `z`. |
| `person_blob_max_major_axis_m` | `0.80` | Maximum major-axis footprint size for a normal accepted blob. |
| `person_blob_max_minor_axis_m` | `0.70` | Maximum minor-axis footprint size for a normal accepted blob. |
| `person_blob_padding_m` | `0.20` | Padding added to marker dimensions. |

If KMeans and second-pass DBSCAN fail to report any split blobs, the original
unsplit cluster is allowed to publish as one fallback blob while bypassing only
the max major/minor axis rejection.

## Kalman Tracking

| Parameter | Default | Brief definition |
| --- | ---: | --- |
| `enable_kalman_tracking` | `true` | Enables per-blob Kalman tracking and track IDs. |
| `tracking_start_min_x_m` | `0.1` | Minimum `x` for a blob to start or continue tracking. Blobs with smaller `x` are ignored by tracking. |
| `tracking_max_association_distance_m` | `1.5` | Base maximum distance used to associate a detection with an existing track. |
| `tracking_association_growth_per_missed_frame_m` | `0.08` | Extra association radius added for each missed frame. |
| `tracking_max_dynamic_association_distance_m` | `2.5` | Upper clamp for dynamic association distance. |
| `tracking_max_missed_frames` | `5` | Number of missed frames a track can stay alive before being removed. |
| `tracking_min_confirmed_hits` | `2` | Number of matched detections required before a track receives a visible/public ID. Public IDs are recycled after tracks are removed. |
| `tracking_process_noise` | `3.0` | Kalman process noise; higher values let tracks adapt faster but can be less smooth. |
| `tracking_measurement_noise` | `0.08` | Kalman measurement noise; higher values trust detections less and smooth more. |

Dynamic association distance is:

```python
min(
    tracking_max_dynamic_association_distance_m,
    tracking_max_association_distance_m
        + missed_count * tracking_association_growth_per_missed_frame_m,
)
```

## Wall Marker

| Parameter | Default | Brief definition |
| --- | ---: | --- |
| `publish_wall_marker` | `true` | Publishes the wall marker in RViz. |
| `wall_marker_min_x_m` | `-0.1` | Wall marker minimum x. |
| `wall_marker_max_x_m` | `0.1` | Wall marker maximum x. |
| `wall_marker_min_y_m` | `-2.5` | Wall marker minimum y. |
| `wall_marker_max_y_m` | `2.5` | Wall marker maximum y. |

## Launch-Only Static Transform

These are used by `phase2_full.launch.py` to publish the static transform from
the fixed/world frame to the LiDAR frame.

| Parameter | Default | Brief definition |
| --- | ---: | --- |
| `x` | `0.0` | LiDAR translation x in meters. |
| `y` | `0.0` | LiDAR translation y in meters. |
| `z` | `2.4` | LiDAR translation z in meters. |
| `roll` | `0.0` | LiDAR roll in degrees. |
| `pitch` | `-60.0` | LiDAR pitch in degrees. |
| `yaw` | `180.0` | LiDAR yaw in degrees. |

## Tracked-Location Plot Script Options

These options belong to `scripts/plot_out_heatmap.py`.

| Option | Default | Brief definition |
| --- | ---: | --- |
| `--input-dir` | `out_tracked_locations` | Directory containing tracked-person JSON frames. |
| `--output-dir` | `out_tracked_locations_plots` | Directory for plot and MP4 outputs. |
| `--x-min` | `0.0` | Minimum x kept for plotting/counting. |
| `--x-max` | `4.0` | Maximum x kept for plotting/counting. |
| `--y-min` | `-3.0` | Minimum y kept for plotting/counting. |
| `--y-max` | `3.0` | Maximum y kept for plotting/counting. |
| `--circle-radius` | `0.12` | Radius of each plotted person-location circle. |
| `--count-window-seconds` | `5.0` | Time window for majority-vote people count. |
| `--frame-step` | `1` | Render every Nth JSON frame in the MP4; count plot still uses all frames. |
| `--fps` | `30` | MP4 frames per second. |
| `--dpi` | `80` | MP4 rendering DPI. |
