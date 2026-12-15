"""Object storage for the pipeline: Cloudflare R2 in production, a dict in tests."""

from typing import Protocol

R2_VARS = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")


class Store(Protocol):
    def list(self, prefix: str) -> list[str]: ...

    def exists(self, key: str) -> bool: ...

    def get_bytes(self, key: str) -> bytes: ...

    def put_bytes(self, key: str, data: bytes, *, overwrite: bool = False) -> None: ...

    def delete(self, key: str) -> None: ...

    def move(self, src: str, dst: str) -> None: ...


class MemoryStore:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def list(self, prefix: str) -> list[str]:
        return sorted(key for key in self.objects if key.startswith(prefix))

    def exists(self, key: str) -> bool:
        return key in self.objects

    def get_bytes(self, key: str) -> bytes:
        if key not in self.objects:
            raise FileNotFoundError(key)
        return self.objects[key]

    def put_bytes(self, key: str, data: bytes, *, overwrite: bool = False) -> None:
        if not overwrite and key in self.objects:
            raise FileExistsError(key)
        self.objects[key] = bytes(data)

    def delete(self, key: str) -> None:
        self.objects.pop(key, None)

    def move(self, src: str, dst: str) -> None:
        self.put_bytes(dst, self.get_bytes(src), overwrite=True)
        self.delete(src)


class R2Store:
    """One R2 bucket through the S3 API (boto3 is imported only when used)."""

    def __init__(self, env: dict[str, str]) -> None:
        missing = [name for name in R2_VARS if not env.get(name)]
        if missing:
            raise RuntimeError(f"missing R2 settings: {', '.join(missing)}")
        import boto3

        self.bucket = env["R2_BUCKET"]
        self.client = boto3.client(
            "s3",
            endpoint_url=f"https://{env['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
            aws_access_key_id=env["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=env["R2_SECRET_ACCESS_KEY"],
            region_name="auto",
        )

    def list(self, prefix: str) -> list[str]:
        keys = []
        for page in self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix):
            keys.extend(item["Key"] for item in page.get("Contents", []))
        return sorted(keys)

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise
        return True

    def get_bytes(self, key: str) -> bytes:
        from botocore.exceptions import ClientError

        try:
            return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
                raise FileNotFoundError(key) from exc
            raise

    def put_bytes(self, key: str, data: bytes, *, overwrite: bool = False) -> None:
        if not overwrite and self.exists(key):
            raise FileExistsError(key)
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data)

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def move(self, src: str, dst: str) -> None:
        self.client.copy_object(Bucket=self.bucket, Key=dst, CopySource={"Bucket": self.bucket, "Key": src})
        self.delete(src)
