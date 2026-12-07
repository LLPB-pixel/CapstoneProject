#!/bin/bash
# Levanta el servidor Prompt Guard desde cualquier ubicacion del repo.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

# Activar entorno virtual local si existe
if [ -d ".venv" ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

export MISTRAL_API_KEY="${MISTRAL_API_KEY:-}"
export GROQ_API_KEY="${GROQ_API_KEY:-}"
if [ -z "${JWT_SECRET_KEY:-}" ]; then
    export JWT_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(64))')"
fi

PORT="${PORT:-8000}"

echo "========================================="
echo "  Prompt Guard - Servidor"
echo "========================================="
echo "Puerto: $PORT"
echo "Presiona Ctrl+C para detener"
echo "========================================="

PYTHONPATH=src python -m uvicorn api.main:app --host 0.0.0.0 --port "$PORT"
