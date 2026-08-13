FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1

# ffmpeg: muxes TEST_VIDEO_PATH's own audio track into TEST_MODE clips
# (cv2.VideoWriter, used for the video itself, is video-only) -- see
# mux_test_clip_audio in main.py.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py unattended_object_algo.py siglip_verifier.py config_loader.py config.cfg ./

EXPOSE 8081 8085
CMD ["python", "main.py"]
