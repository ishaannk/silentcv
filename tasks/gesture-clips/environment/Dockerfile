FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
RUN pip install --no-cache-dir torch==2.16.0+cpu numpy==2.5.5 opencv-python-headless==5.1.0.95 --extra-index-url https://download.pytorch.org/whl/cpu
ENV OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY app/ /app/
# The generator is mounted only for this step, so the agent never sees it.
RUN --mount=type=bind,source=make_data.py,target=/make_data.py python /make_data.py data train
RUN python -m gesture.prepare && python -m gesture.train
