FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1

# cv2 and mera2.rt (already installed in the bind-mounted mera-env, see
# below) still dynamically link against these system libs at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libunwind8 \
    && rm -rf /var/lib/apt/lists/*

# mera-env is NOT copied into the image: it's a uv-managed venv whose
# bin/python is a symlink to an interpreter outside itself, and its console
# scripts have shebangs baked to the host path where the vendor installer
# first unpacked it. None of that survives a COPY. Instead it — and the uv
# python directory it points to — are bind-mounted at runtime from the host
# (see docker-compose.yml). It already provides everything this service
# needs: numpy, cv2, onnxruntime, PIL, tokenizers, mera, mera_models,
# torch, transformers, ultralytics (for yoloe.py / xclip_engine.py).
ENV PATH="/mera-env/bin:${PATH}"

WORKDIR /app
COPY main.py yoloe.py xclip_engine.py videomae_cpu_engine.py config_loader.py config.cfg ./

EXPOSE 8084
CMD ["python", "main.py"]
