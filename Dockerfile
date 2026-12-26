# syntax=docker/dockerfile:1
# Image for the prediction API. Build from the repository root:
#   docker build -t heart-disease-api:1.0.0 .
FROM python:3.13.5-slim-bookworm

WORKDIR /app

# Show log lines at once, and do not try to write .pyc files (the file system may be read-only).
# PYTHONPATH lets Python find our package without installing it.
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_DIR=/app/models

# Dependencies come before the code, so that editing code does not reinstall them.
COPY requirements-serve.txt constraints.txt ./
# The optional secret is an extra root certificate, for machines whose antivirus or proxy
# re-signs HTTPS. A secret is only mounted during this step and is not stored in the image.
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -f /run/secrets/extra_ca ]; then export PIP_CERT=/run/secrets/extra_ca; fi; \
    pip install --no-cache-dir -r requirements-serve.txt

COPY src/ /app/src/

# To package the stand-in model instead: --build-arg MODEL_SOURCE=build/stub-model
ARG MODEL_SOURCE=models
COPY ${MODEL_SOURCE}/ /app/models/

# A numeric ID, because Kubernetes "runAsNonRoot" cannot check a user name.
USER 10001

EXPOSE 8000

# The slim image has no curl. urlopen raises an error, so exits non-zero, unless it gets 200.
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

# The exec form makes uvicorn process 1, so it receives the stop signal and exits cleanly.
# 0.0.0.0 is needed for the port to be reachable from outside the container.
CMD ["python", "-m", "uvicorn", "heart_disease.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
