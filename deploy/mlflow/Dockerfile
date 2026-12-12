# MLflow tracking server: the official image plus the Postgres driver (backend store) and boto3
# (artifacts on R2, which speaks the S3 API).
FROM ghcr.io/mlflow/mlflow:v3.18.1
RUN pip install --no-cache-dir psycopg2-binary==2.9.13 boto3==1.44.19
