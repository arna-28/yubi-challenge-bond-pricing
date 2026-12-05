# Reproducible runtime: pinned base image tag + fully pinned requirements.lock
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Dependencies first so code edits don't invalidate the layer cache.
# --no-deps: nothing outside the lockfile can sneak in.
COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY data ./data

# Default: run the invariant suite, then the end-to-end demo + benchmark.
CMD ["sh", "-c", "python -m pytest -q && python -m bondpricer demo"]
