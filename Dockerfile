# Build the browser bundle and run the CPU-only composition in a separate slim image.
FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/index.html frontend/tsconfig.json frontend/vite.config.ts ./
COPY frontend/public ./public
COPY frontend/src ./src
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY deploy/cpu-serving/requirements-py312.txt ./requirements-py312.txt
RUN python -m pip install --no-cache-dir -r requirements-py312.txt \
    && python -m pip check \
    && useradd --no-create-home --uid 10001 lab
COPY src/inferencelab ./src/inferencelab
COPY --from=frontend /build/dist ./frontend/dist
USER 10001
EXPOSE 8765
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/ready', timeout=2).close()"]
CMD ["python", "-m", "inferencelab.flight_recorder_server", "--container", "--port", "8765"]
