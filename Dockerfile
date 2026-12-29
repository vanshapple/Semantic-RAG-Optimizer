# Stage 1: Build React + TypeScript frontend
FROM node:20-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Lightweight Python + ONNX Runtime backend serving FastAPI & static UI
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf_cache \
    RAG_DB_PATH=/app/backend/data/rag_optimizer.db \
    SEED_DEMO_BENCHMARK=1

WORKDIR /app

COPY backend/requirements-docker.txt ./backend/requirements-docker.txt
RUN pip install --no-cache-dir -r backend/requirements-docker.txt

# Pre-download all-MiniLM-L6-v2 ONNX weights for fast cold starts
RUN python -c "from huggingface_hub import hf_hub_download; hf_hub_download('sentence-transformers/all-MiniLM-L6-v2', 'tokenizer.json'); hf_hub_download('sentence-transformers/all-MiniLM-L6-v2', 'onnx/model.onnx')"

COPY backend/ ./backend/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Hugging Face Spaces runs containers as non-root UID 1000
RUN useradd -m -u 1000 user && \
    mkdir -p /app/backend/data /app/.hf_cache && \
    chown -R user:user /app

USER user

EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "7860"]
