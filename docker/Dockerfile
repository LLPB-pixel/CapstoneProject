# Dockerfile for Prompt Guard - AI Security System

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    APP_HOME=/app

# System dependencies (curl para el healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencias primero: maxima cache de capas
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Aplicacion
COPY . /app

# Usuario no-root y directorio de base de datos
RUN useradd -m -u 1000 appuser && \
    mkdir -p /app/database && \
    chown -R appuser:appuser /app/database

USER appuser

EXPOSE 8000

VOLUME /app/database

HEALTHCHECK --interval=30s --timeout=3s \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
