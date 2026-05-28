FROM python:3.11-slim

# System deps for OpenCV and PaddleOCR
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
    libgl1 libglib2.0-dev \
    wget curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /server

# Install Python deps first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app code
COPY app/ ./app/

# Pre-warm PaddleOCR models at build time so Railway cold starts are fast
# This downloads and caches model files into /root/.paddlex/
RUN python -c "from app.ocr import _get_ocr; _get_ocr(); print('PaddleOCR models cached.')"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
