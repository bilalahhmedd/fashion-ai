FROM python:3.10-slim

# Python environment settings
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Install inference dependencies
COPY requirements-inference.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-inference.txt

# Copy application source code
COPY src/ ./src/

# Copy model checkpoint
COPY experiments/full_data_baseline/checkpoints/best_model.pth \
     ./experiments/full_data_baseline/checkpoints/best_model.pth

# Copy label mappings
COPY data/processed/label_maps.json \
     ./data/processed/label_maps.json

# Expose API port
EXPOSE 8000

# Start FastAPI application
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]