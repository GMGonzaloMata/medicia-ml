# Imagen de inferencia de SHD para SageMaker. No contiene el modelo: SageMaker monta el artefacto en /opt/ml/model.
# Construir (desde esta carpeta):
#   docker build --platform linux/amd64 --provenance=false --sbom=false -t medicia-dev-shd:0.1.0 .
# Base fijada por digest: una etiqueta puede cambiar de contenido.
FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ENV MODEL_DIR=/opt/ml/model \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements-imagen.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-imagen.txt
COPY serve.py .

RUN useradd --system --no-create-home appuser
USER appuser

EXPOSE 8080
# -I: no toma código de la carpeta actual ni de variables de Python.
ENTRYPOINT ["python", "-I", "-B", "/app/serve.py", "--host", "0.0.0.0", "--port", "8080"]
