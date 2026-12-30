FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
RUN pip install --no-cache-dir torch==2.16.0+cpu numpy==2.5.5 opencv-python-headless==5.1.0.95 --extra-index-url https://download.pytorch.org/whl/cpu
ENV OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
RUN useradd --uid 1500 --create-home runner
WORKDIR /tests
COPY . /tests/
RUN python make_data.py train train && python make_data.py hidden hidden && chmod 700 /tests
WORKDIR /app
