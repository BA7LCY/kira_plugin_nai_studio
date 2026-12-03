"""备份专用的匿名暂存文件：每张原图的散列和范围随索引保存。"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import BinaryIO

from .assets import MAX_ASSET_BYTES

BLOCK_SIZE = 512 * 1024


@dataclass(frozen=True, slots=True)
class BackupBlob:
    stream: BinaryIO
    offset: int
    size: int
    digest: str
    owner: str
    owned_digest: str

    def __len__(self):
        return self.size

    def chunks(self):
        for offset in range(0, self.size, BLOCK_SIZE):
            self.stream.seek(self.offset + offset)
            size = min(self.size - offset, BLOCK_SIZE)
            raw = self.stream.read(size)
            if len(raw) != size:
                raise ValueError("备份原图暂存不完整")
            yield raw

    def read(self) -> bytes:
        self.stream.seek(self.offset)
        data = self.stream.read(self.size)
        if len(data) != self.size:
            raise ValueError("备份原图暂存不完整")
        return data

    def matches(self, data: bytes) -> bool:
        if self.size != len(data):
            return False
        view = memoryview(data)
        return all(part == view[start:start + len(part)]
                   for start, part in zip(range(0, self.size, BLOCK_SIZE), self.chunks()))


class BlobStage:
    def __init__(self, stream: BinaryIO, owner: str):
        self.stream = stream
        self.owner = owner

    def capture(self, source: BinaryIO, size: int) -> BackupBlob:
        if not 1 <= size <= MAX_ASSET_BYTES:
            raise ValueError("备份条目超过大小限制")
        offset = self.stream.seek(0, io.SEEK_END)
        digest, owned = hashlib.sha256(), hashlib.sha256(self.owner.encode())
        remaining = size
        while remaining:
            chunk = source.read(min(remaining, BLOCK_SIZE))
            if not chunk or len(chunk) > remaining:
                raise ValueError("备份条目大小不一致")
            self.stream.write(chunk)
            remaining -= len(chunk)
            digest.update(chunk)
            owned.update(chunk)
        if source.read(1):
            raise ValueError("备份条目大小不一致")
        return BackupBlob(self.stream, offset, size, digest.hexdigest(), self.owner, owned.hexdigest())

    def add(self, data: bytes) -> BackupBlob:
        with io.BytesIO(data) as source:
            return self.capture(source, len(data))


def read_blob(data: bytes | BackupBlob) -> bytes:
    return data.read() if isinstance(data, BackupBlob) else data


def blob_digest(data: bytes | BackupBlob) -> str:
    return data.digest if isinstance(data, BackupBlob) else hashlib.sha256(data).hexdigest()


def owned_digest(owner: str, data: bytes | BackupBlob) -> str:
    if isinstance(data, BackupBlob):
        if data.owner != owner:
            raise ValueError("备份原图归属不一致")
        return data.owned_digest
    digest = hashlib.sha256(owner.encode())
    digest.update(data)
    return digest.hexdigest()
