#!/bin/bash
export WEBOTS_HOME="/Applications/Webots.app"
export PYTHONPATH="/Applications/Webots.app/Contents/lib/controller/python"
exec "$HOME/Documents/mavic/cnn_env/bin/python" "$HOME/Documents/mavic/controllers/manual_drone/manual_drone.py"
