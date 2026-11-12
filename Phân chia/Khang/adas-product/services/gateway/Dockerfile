# Build context = the product folder:  docker build -f services/gateway/Dockerfile -t adas-gateway .
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PRODUCT_ROOT=/app SHARED_DIR=/shared
WORKDIR /app
COPY services/gateway/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
COPY services/gateway/*.py /app/services/gateway/
RUN useradd --create-home --uid 10001 adas && mkdir -p /shared /app/data && chown -R adas /shared /app
USER adas
WORKDIR /app/services/gateway
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status==200 else 1)"
CMD ["python", "-m", "uvicorn", "app:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
