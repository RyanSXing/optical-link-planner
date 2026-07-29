# Multi-stage. The builder has uv and a compiler toolchain; the runtime has
# neither -- only the built virtualenv and a non-root user. Keeping compilers
# out of the final image is both a size win and a smaller attack surface.
# `make image-sizes` records both stages so the reduction is a measured number.

# ---------- builder ----------
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /build

# Dependency layer first: it changes far less often than the source, so edits to
# optical/ or planner/ do not re-resolve or re-download anything.
COPY pyproject.toml README.md ./
RUN uv venv /opt/venv --python 3.12 \
 && uv pip install --python /opt/venv/bin/python \
      "numpy>=2.0" "scipy>=1.14" \
      "sqlalchemy>=2.0" "psycopg[binary]>=3.2" "pandas>=2.2" \
      "fastapi>=0.115" "uvicorn[standard]>=0.32" "pydantic>=2.9" \
      "matplotlib>=3.9"

COPY optical/ ./optical/
COPY planner/ ./planner/
COPY warehouse/ ./warehouse/
COPY api/ ./api/
COPY scripts/ ./scripts/
COPY data/ ./data/

# ---------- runtime ----------
FROM python:3.12-slim AS runtime

# libpq for psycopg, and nothing else. No gcc, no build headers.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libpq5 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 olp

COPY --from=builder --chown=olp:olp /opt/venv /opt/venv
WORKDIR /app
COPY --from=builder --chown=olp:olp /build /app

# PYTHONPATH rather than an editable install: `uv pip install -e .` writes a
# .pth pointing at the builder's /build, which does not exist in this stage, so
# imports would fail at runtime with ModuleNotFoundError. The source lives at
# /app and is put on the path directly.
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER olp

# Overridden per service in docker-compose.yml.
CMD ["python", "-c", "import optical, planner; print('optical-link-planner image OK')"]
