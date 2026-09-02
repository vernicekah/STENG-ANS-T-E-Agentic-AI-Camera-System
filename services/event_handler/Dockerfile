FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1

# ffmpeg/ffprobe: probing clips for an audio stream and extracting it as raw
# PCM for yamnet (see audio_helper.py) -- cv2 (video_helper.py) is video-only.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libnss-mdns \
    && rm -rf /var/lib/apt/lists/*

# Ensure glibc sends .local lookups to nss-mdns/Avahi before normal DNS.
RUN sed -i 's/^hosts:.*/hosts:          files mdns4_minimal [NOTFOUND=return] dns mdns4/' /etc/nsswitch.conf

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py video_helper.py audio_helper.py severity.py ppe_tracking.py action_fusion.py intern_alert.py config_loader.py config.cfg ./

EXPOSE 8082
CMD ["python", "main.py"]
