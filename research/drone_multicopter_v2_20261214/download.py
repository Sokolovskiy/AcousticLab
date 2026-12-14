"""Bounded, disk-cached HTTP ranges with exact response validation."""
import io
import time
from pathlib import Path

import requests

from research.drone_multicopter_v2_20261214.core import LAB, digest


class RemoteFile(io.RawIOBase):
    def __init__(self, url, size):
        import hashlib
        self.url, self.size, self.position = url, size, 0
        self.directory = LAB / "data" / "ranges" / hashlib.sha256(url.encode()).hexdigest()[:16]
        self.directory.mkdir(parents=True, exist_ok=True)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if self.position < 0:
            raise ValueError("Negative offset")
        return self.position

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.position + size)
        start = self.position
        if end <= start:
            return b""
        if end - start > 32 * 1024 * 1024:
            raise ValueError("Refusing oversized range")
        requested_start, requested_end = start, end
        block = 1024 * 1024
        start = (start // block) * block
        end = min(self.size, ((end + block - 1) // block) * block)
        path = self.directory / f"{start}-{end}.bin"
        if path.exists():
            data = path.read_bytes()
        else:
            error = None
            for attempt in range(3):
                try:
                    separator = "&" if "?" in self.url else "?"
                    with requests.get(f"{self.url}{separator}acoustic_range={start}-{end}", stream=True,
                                      headers={"Range": f"bytes={start}-{end-1}"}, timeout=(15, 35)) as response:
                        response.raise_for_status()
                        if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end-1}/{self.size}":
                            raise ValueError("Range response mismatch")
                        chunks, received = [], 0
                        for chunk in response.iter_content(1024*1024):
                            received += len(chunk)
                            if received > end-start:
                                raise ValueError("Oversized range body")
                            chunks.append(chunk)
                        data = b"".join(chunks)
                    if len(data) != end-start:
                        raise ValueError("Truncated range")
                    import uuid
                    temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
                    temporary.write_bytes(data)
                    temporary.replace(path)
                    break
                except (requests.RequestException, ValueError) as exc:
                    error = exc
                    print("Range retry", start, end, attempt+1, str(exc)[:160], flush=True)
                    time.sleep(attempt+1)
            else:
                raise RuntimeError(f"Range acquisition failed: {error}")
        if len(data) != end-start:
            raise ValueError("Invalid cached range")
        self.position = requested_end
        return data[requested_start-start:requested_end-start]


def download(url, path, expected_sha=None, limit=200*1024*1024):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            count = 0
            with temporary.open("wb") as stream:
                for block in response.iter_content(1024*1024):
                    count += len(block)
                    if count > limit:
                        raise ValueError("Download exceeded bounded size")
                    stream.write(block)
        temporary.replace(path)
    if expected_sha and digest(path) != expected_sha:
        raise ValueError("Published SHA256 mismatch")
    return path
