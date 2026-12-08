FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV PYTHONPATH="/app/cv_engine:/app/deep-person-reid"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    gcc \
    g++ \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch
RUN pip install --upgrade pip && \
    pip install torch==2.15.0+cpu torchvision==0.29.2+cpu \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

# Copy application code and AI model
COPY web_app /app/web_app
COPY cv_engine /app/cv_engine
COPY deep-person-reid /app/deep-person-reid
COPY yolov8n.pt /app/yolov8n.pt

WORKDIR /app/web_app

EXPOSE 8000

CMD ["sh", "-c", "python manage.py migrate && python manage.py runserver 0.0.0.0:8000"]
