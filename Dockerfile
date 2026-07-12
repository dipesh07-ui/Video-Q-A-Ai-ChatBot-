# ── Stage 1: install deps with uv (much faster than pip) ────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY nlp_fastApi/requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt

# ── Stage 2: final slim image ─────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        curl \
        unzip \
    && curl -fsSL https://deno.land/install.sh | DENO_INSTALL=/usr/local sh \
    && apt-get purge -y curl unzip \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

ENV PATH="/usr/local/bin:${PATH}"

# copy installed python packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY cookies.txt ./cookies.txt

# copy only what's needed to run
COPY core/ ./core/
COPY nlp_fastApi/ ./nlp_fastApi/
COPY utils/ ./utils/

EXPOSE 8001
CMD ["uvicorn", "nlp_fastApi.main:app", "--host", "0.0.0.0", "--port", "8001"]
