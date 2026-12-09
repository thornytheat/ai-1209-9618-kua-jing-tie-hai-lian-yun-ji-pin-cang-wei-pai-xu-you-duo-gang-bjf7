# Python 3.11 standard library runtime only; no third-party dependencies.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY config ./config
COPY src ./src
COPY tests ./tests

EXPOSE 18377

CMD ["python3", "-m", "railsea_lcl_rank.cli", "serve", "--host", "0.0.0.0", "--port", "18377"]
