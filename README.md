# CSE-180-final-project
The robot will be search a warehouse for people

Use this command to run the search pkg:
ros2 run search search --ros-args -p use_sim_time:=true
This is for detector (PYTHONPATH="/.venv/lib/python3.12/site-packages:$PYTHONPATH" ros2 run detector detector_node --ros-args -p use_sim_time:=true)

add this to requirments txt in docker
`ultralytics
numpy<2`

# testing the detector
The detector pipeline is working: it receives camera images and publishes detection messages. But because the array is empty, **we haven’t yet confirmed that YOLO recognizes a person**. A person needs to be in the camera’s view, and the node doesn’t draw boxes in VNC. `search` isn’t needed for this detector test.

Here’s a README section you can paste:

```markdown
## Testing the YOLO detector

The detector subscribes to `/rgbd_camera/image` (`sensor_msgs/msg/Image`, encoding `rgb8`) and publishes person detections on `/detections` as `vision_msgs/msg/Detection2DArray`. It uses pretrained YOLOv8n weights, runs on the CPU, and processes up to 3 images per second. The confidence threshold is 0.50.

### Build the Docker image

The Docker requirements include `ultralytics` and `numpy<2`. The NumPy pin is needed for compatibility with ROS Jazzy's compiled `cv_bridge`.

From PowerShell in `MRTP/docker`:

```powershell
make build-image
```

### Start the warehouse simulation

Start a project shell:

```powershell
make bash
```

Inside the container, launch Gazebo and Nav2:

```bash
ros2 launch gazeboenvs tb4_warehouse.launch.py use_rviz:=True
```

Leave the simulation running. The simulated camera publishes images on `/rgbd_camera/image`.

### Build and run the detector

Open another PowerShell window in `MRTP/docker` and start a second project shell:

```powershell
make bash
```

Inside the second container:

```bash
cd /MRTP/MRTP/src/CSE180
colcon build --packages-select detector
source install/setup.bash
PYTHONPATH="/.venv/lib/python3.12/site-packages:$PYTHONPATH" ros2 run detector detector_node --ros-args -p use_sim_time:=true
```

In another ROS shell, inspect the output:

```bash
ros2 topic echo /detections
```

An empty `detections` array means the node received and processed an image but found no person above the confidence threshold in that frame. To confirm positive detection, place a person in the camera's view and look for a bounding box and confidence score. The detector publishes messages; it does not draw boxes in the VNC window.
```

One limitation to document: an empty array confirms the image-to-message path is running, but **positive person detection still needs to be tested** by pointing the camera at a person.
