FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ESP_PORT=8080

WORKDIR /app

# 创建非特权运行用户（对齐内部 PaaS 安全审计要求）
RUN groupadd -r ocpuser && useradd -r -g ocpuser -d /app -s /sbin/nologin ocpuser

COPY pyproject.toml README.md ./
COPY src ./src
COPY sql ./sql

RUN pip install --upgrade pip && \
    pip install . && \
    chown -R ocpuser:ocpuser /app

USER ocpuser

EXPOSE 8080

CMD ["uvicorn", "esp_agent.main:app", "--host", "0.0.0.0", "--port", "8080"]
