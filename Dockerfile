# ──────────────────────────────────────────────────────────────────────────────
# ANLI NLI Classifier — Inference API
# ──────────────────────────────────────────────────────────────────────────────
# Build:  docker build -t nli-classifier .
# Run:    docker run -p 8000:8000 nli-classifier
#
# To use your fine-tuned model from a local directory:
#   docker run -p 8000:8000 \
#     -v /path/to/your/saved_model:/app/model \
#     -e MODEL_PATH=/app/model \
#     nli-classifier
# ──────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy and install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app.py .

# ── Environment variables (overridable at runtime) ─────────────────────────
# Default: loads MoritzLaurer's pre-trained NLI model from HuggingFace Hub.
# To use a fine-tuned model, mount it and set MODEL_PATH=/app/model
ENV MODEL_PATH=MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
ENV MAX_LENGTH=256
# Silence HuggingFace progress bars in production logs
ENV HF_HUB_DISABLE_PROGRESS_BARS=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
