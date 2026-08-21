FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1

# Resolve dashboard.local through the camera host's Avahi daemon. The
# /run/avahi-daemon socket is bind-mounted by docker-compose.yml.
RUN apt-get update && apt-get install -y --no-install-recommends libnss-mdns \
    && rm -rf /var/lib/apt/lists/*

# Ensure glibc sends .local lookups to nss-mdns/Avahi before normal DNS.
RUN sed -i 's/^hosts:.*/hosts:          files mdns4_minimal [NOTFOUND=return] dns mdns4/' /etc/nsswitch.conf

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py config_loader.py config.cfg ./

EXPOSE 8083
CMD ["python", "main.py"]
