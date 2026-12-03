# CSE-180-final-project
The robot will be search a warehouse for people

Use this command to run the search pkg:
ros2 run search search --ros-args -p use_sim_time:=true
This is for detector (PYTHONPATH="/.venv/lib/python3.12/site-packages:$PYTHONPATH" ros2 run detector detector_node --ros-args -p use_sim_time:=true)

add this to requirments txt in docker
`ultralytics
numpy<2`
