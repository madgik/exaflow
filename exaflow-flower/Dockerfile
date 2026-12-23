FROM python:3.12-slim-trixie
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 10001 appuser && useradd -m -u 10001 -g appuser appuser
WORKDIR /opt/flower
ENV UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    FLWR_TELEMETRY_ENABLED=0 FLWR_DISABLE_UPDATE_CHECK=1 \
    FLWR_HOME=/home/appuser/.flwr OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    VIRTUAL_ENV=/opt/flower/.venv PATH=/opt/flower/.venv/bin:$PATH
COPY exaflow-flower/pyproject.toml exaflow-flower/uv.lock exaflow-flower/.gitignore ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
COPY exaflow-flower/exaflower ./exaflower
USER appuser
CMD ["python", "-m", "exaflower.coordinator"]
