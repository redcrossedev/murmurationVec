# Dockerfile
FROM python:3.12-slim

# Install system dependencies (add more as needed for ML libs)
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first (for caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Default corpus/vector paths (can override in compose)
ENV CORPUS_GENERATED_DIR=/data/generated
ENV VECTOR_STORE_DIR=/data/vectors

# Expose API port
EXPOSE 8001

# Run FastAPI (adjust if using different entrypoint)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]