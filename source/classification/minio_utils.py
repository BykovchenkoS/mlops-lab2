import os
from datetime import datetime
from pathlib import Path
from minio import Minio

from .config import (
    MINIO_URL, MINIO_USER, MINIO_PASSWORD, MINIO_SECURE,
    BUCKET_DATASETS, BUCKET_PROCESSED, BUCKET_MODELS, BUCKET_EXPERIMENTS,
    METRICS_DIR, PLOTS_DIR, HEATMAPS_DIR,
)


def get_minio_client() -> Minio:
    return Minio(
        MINIO_URL,
        access_key=MINIO_USER,
        secret_key=MINIO_PASSWORD,
        secure=MINIO_SECURE,
    )


def _ensure_bucket(client: Minio, bucket: str) -> None:
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)


def download_dataset_from_minio(
    dataset_name: str = "yolo_dataset",
    local_path: Path | None = None,
) -> Path:
    if local_path is None:
        local_path = Path("/workspace/dataset_yolo")

    if local_path.exists():
        images = list(local_path.rglob("*.jpg")) + list(local_path.rglob("*.png"))
        if images:
            print(f"[OK] Dataset already exists at {local_path} ({len(images)} images)")
            return local_path

    print("[*] Downloading dataset from MinIO ...")
    client = get_minio_client()
    bucket = BUCKET_PROCESSED

    if not client.bucket_exists(bucket):
        print(f"[WARN] Bucket '{bucket}' does not exist in MinIO")
        return local_path

    prefix = f"{dataset_name}/"
    objects = list(client.list_objects(bucket, prefix=prefix, recursive=True))
    if not objects:
        print(f"[WARN] No objects found in {bucket}/{prefix}")
        return local_path

    downloaded = 0
    for obj in objects:
        rel = obj.object_name.replace(prefix, "")
        if not rel:
            continue
        dst = local_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        client.fget_object(bucket, obj.object_name, str(dst))
        downloaded += 1

    print(f"[OK] Downloaded {downloaded} files to {local_path}")
    return local_path


def upload_model_to_minio(model_path: Path, stage: str) -> str:
    client = get_minio_client()
    _ensure_bucket(client, BUCKET_MODELS)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    obj_name = f"yolo_{stage}/{ts}/best.pt"
    client.fput_object(BUCKET_MODELS, obj_name, str(model_path))

    uri = f"s3://{BUCKET_MODELS}/{obj_name}"
    print(f"[OK] Model uploaded to MinIO: {uri}")
    return uri


def upload_experiment_artifacts(stage: str) -> int:
    client = get_minio_client()
    _ensure_bucket(client, BUCKET_EXPERIMENTS)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"yolo_{stage}/{ts}"
    uploaded = 0

    for local_dir, remote_sub in [
        (METRICS_DIR, "metrics"),
        (PLOTS_DIR, "plots"),
        (HEATMAPS_DIR, "heatmaps"),
    ]:
        if not local_dir.exists():
            continue
        for fp in local_dir.glob("*"):
            if fp.is_file() and stage in fp.name:
                client.fput_object(
                    BUCKET_EXPERIMENTS,
                    f"{prefix}/{remote_sub}/{fp.name}",
                    str(fp),
                )
                uploaded += 1

    if uploaded:
        print(f"[OK] Uploaded {uploaded} artifacts for '{stage}' to MinIO/{BUCKET_EXPERIMENTS}")
    return uploaded
