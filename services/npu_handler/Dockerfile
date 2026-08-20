FROM ubuntu:24.04

ENV PYTHONUNBUFFERED=1 DEBIAN_FRONTEND=noninteractive

# cv2, mera2.rt, tensorflow (yamnet) and sounddevice (live audio capture) --
# already installed in the bind-mounted mera-env, see below -- still
# dynamically link against these system libs at runtime. onednn-cpu-gomp
# is a pip package (in mera-env), but compiled MERA deployments' CPU-resident
# subgraphs also need libgomp1/ocl-icd-libopencl1/libgoogle-glog0v6/
# libboost-graph-dev at the OS level (mirrors EdgeCortix's own supported
# combo for MERA SDK v2.6.0, install_mera/install_os_dependencies.sh).
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 ocl-icd-libopencl1 libgoogle-glog0v6 libboost-graph-dev \
    libgl1 libglib2.0-0 libunwind8 \
    libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

# mera-env is NOT copied into the image: it's a uv-managed venv whose
# bin/python is a symlink to an interpreter outside itself, and its console
# scripts have shebangs baked to the host path where it was first built.
# None of that survives a COPY. Instead it -- and the uv python directory it
# points to -- are bind-mounted at runtime from the host (see
# docker-compose.yml). It already provides everything this service needs:
# numpy, cv2, onnxruntime, PIL, tokenizers, mera, mera_models, torch,
# transformers, ultralytics+CLIP (yoloe.py/xclip_engine.py), tensorflow
# (yamnet_utils.py), sounddevice (live_audio.py), kafka-python-ng.
ENV PATH="/mera-env/bin:${PATH}"

WORKDIR /app
COPY main.py yoloe.py xclip_engine.py videomae_engine.py fusion_engine.py \
     dino_npu_glue.py c2psa_detect_cpu.py config_loader.py config.cfg \
     live_audio.py yamnet_utils.py whisper_utils.py distilbert_utils.py ./
COPY kd/ ./kd/
COPY config/ ./config/

EXPOSE 8084
CMD ["python", "main.py"]
