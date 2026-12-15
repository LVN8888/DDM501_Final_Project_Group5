# Python and the ML packages match the training machine (models/manifest.json records both):
# the model is a pickle, so it must be loaded with the versions it was saved with.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /srv/credit-api

COPY requirements.txt requirements-ml.txt ./
# boto3 (R2 registry) and mlflow-skinny (training records) are only used outside the image.
RUN grep -v -E '^(boto3|mlflow-skinny)==' requirements-ml.txt > /tmp/requirements-serve.txt \
    && python -m pip install --no-cache-dir -r requirements.txt -r /tmp/requirements-serve.txt \
    && rm /tmp/requirements-serve.txt

COPY ml/ ml/
COPY app/ app/
# model.joblib, metadata.json and monitoring_baseline.json when they were pulled before the build
# (make pull-model, CI, deploy). Without them the API needs MOCK_MODEL=true to be ready.
COPY models/ models/

USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
