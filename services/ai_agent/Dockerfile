FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py ml_tree.py ./
COPY final_classifier/ ./final_classifier/
COPY models/ ./models/
COPY router_model/ ./router_model/

EXPOSE 8083
CMD ["python", "main.py"]
