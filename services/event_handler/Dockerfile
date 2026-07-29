FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py video_helper.py config_loader.py config.cfg ./

EXPOSE 8082
CMD ["python", "main.py"]
