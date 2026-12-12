-- Runs once, when the Postgres data volume is empty. The airflow database is created from
-- POSTGRES_DB; MLflow keeps its tracking and registry data in its own database.
CREATE DATABASE mlflow OWNER credit;
