# YTCG Shorts bot. Build: docker compose build   Run: docker compose run --rm ytcg run
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --timeout 120 --retries 10 -r requirements.txt
COPY assets assets
COPY config.yaml .
COPY ytcg ytcg
ENTRYPOINT ["python", "-m", "ytcg"]
CMD ["run"]
