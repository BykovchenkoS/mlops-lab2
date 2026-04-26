#!/bin/bash
set -e

echo "===== Airflow initialisation ====="

echo "[1/3] Initialising Airflow DB ..."
airflow db init

echo "[2/3] Creating admin user ..."
airflow users create \
    --username admin \
    --firstname Admin \
    --lastname User \
    --role Admin \
    --email admin@example.com \
    --password admin \
    || echo "User 'admin' already exists, skipping."

echo "[3/3] Creating MinIO connection ..."
airflow connections add minio_default \
    --conn-type aws \
    --conn-login minioadmin \
    --conn-password minioadmin \
    --conn-extra '{"endpoint_url": "http://minio:9000"}' \
    || echo "Connection 'minio_default' already exists, skipping."

echo "===== Airflow ready ====="
exit 0
