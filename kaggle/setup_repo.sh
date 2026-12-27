#!/bin/bash
# Prepare a Kaggle machine: a Python with the same packages as the Docker images, outside the
# notebook's own Python. /root is private, so agents cannot read this repo and its solutions.
set -e
chmod 700 /root /kaggle/working
export UV_PYTHON_INSTALL_DIR=/opt/python UV_CACHE_DIR=/root/uv-cache
pip install -q uv
uv venv -q --python 3.12 /opt/tasks
uv pip install -q --link-mode copy --python /opt/tasks/bin/python torch==2.16.0+cpu numpy==2.5.5 \
  opencv-python-headless==5.1.0.95 --extra-index-url https://download.pytorch.org/whl/cpu
# uv only creates /opt/python if the machine has no Python 3.12 of its own. Other folders in /opt can be read-only.
for folder in /opt/python /opt/tasks; do
  if [ -d "$folder" ]; then chmod -R a+rX "$folder"; fi
done
# Agents run as users without any rights. Stop here if such a user cannot use this Python.
setpriv --reuid 1500 --regid 1500 --clear-groups /opt/tasks/bin/python -c "import cv2, numpy, torch; print('agents can use torch', torch.__version__)"
