#!/bin/bash
# Prepare a Kaggle machine: a Python with the same packages as the Docker images, outside the
# notebook's own Python. /root is private, so agents cannot read this repo and its solutions.
set -e
chmod 700 /root /kaggle/working
export UV_PYTHON_INSTALL_DIR=/opt/python UV_CACHE_DIR=/root/uv-cache
pip install -q uv
uv venv -q --python 3.12 /opt/tasks
uv pip install -q --python /opt/tasks/bin/python torch==2.16.0+cpu numpy==2.5.5 opencv-python-headless==5.1.0.95 \
  --extra-index-url https://download.pytorch.org/whl/cpu
# Not all of /opt: Kaggle's GPU machines have a read-only folder in it.
chmod a+rx /opt && chmod -R a+rX /opt/python /opt/tasks
