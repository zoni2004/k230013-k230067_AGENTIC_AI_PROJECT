# TaleemAI demo image: Streamlit UI (default) or FastAPI backend (see docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TALEEMAI_DB=/app/state/taleemai.db \
    HF_HOME=/app/state/hf-cache

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN useradd --create-home taleemai && mkdir -p /app/state && chown -R taleemai /app/state /app/data
USER taleemai

EXPOSE 8501 8000
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
