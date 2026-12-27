"""Streaming JSON helpers for large preset documents.

The normal import path validates a whole document in memory. These helpers
read and write one top-level entry at a time so a large library can be
transferred without holding the full JSON text or every row in memory.
"""

from __future__ import annotations

import json
import os

READ_CHUNK = 64 * 1024
TRANSFER_DOCUMENT_BYTES = 256 * 1024 * 1024
MAX_STREAM_ENTRIES = 200000
MAX_ENTRY_BYTES = 4 * 1024 * 1024
MAX_UNKNOWN_BYTES = 16 * 1024 * 1024


class JsonStream:
    """A small buffered byte reader with raw-value slicing."""

    def __init__(self, source, max_bytes, too_large_message="预设文件超过传输上限"):
        self.too_large_message = too_large_message
        if hasattr(source, "read"):
            self.file = source
            self._owned = False
        else:
            self.file = open(source, "rb")
            self._owned = True
        self.max_bytes = int(max_bytes)
        self.total = 0
        self._buffer = bytearray()
        self._pos = 0
        self._eof = False
        self._fill(3)
        if self._buffer[self._pos:self._pos + 3] == b"\xef\xbb\xbf":
            self._pos += 3

    def close(self):
        if self._owned:
            self.file.close()

    def _fill(self, count=1):
        while len(self._buffer) - self._pos < count and not self._eof:
            chunk = self.file.read(max(READ_CHUNK, count))
            if not chunk:
                self._eof = True
                break
            self.total += len(chunk)
            if self.total > self.max_bytes:
                raise ValueError(self.too_large_message)
            if self._pos > READ_CHUNK:
                del self._buffer[:self._pos]
                self._pos = 0
            self._buffer.extend(chunk)

    def peek(self):
        self._fill(1)
        if self._pos >= len(self._buffer):
            return -1
        return self._buffer[self._pos]

    def take(self):
        value = self.peek()
        if value >= 0:
            self._pos += 1
        return value

    def skip_space(self):
        while self.peek() in (0x20, 0x09, 0x0A, 0x0D):
            self._pos += 1

    def read_raw(self, limit=MAX_ENTRY_BYTES):
        """Read one complete JSON value and return its source text."""
        self.skip_space()
        first = self.peek()
        if first < 0:
            raise ValueError("JSON 内容意外结束")
        out = bytearray()

        def append(value):
            if len(out) >= limit:
                raise ValueError("单个预设条目过大")
            out.append(value)

        if first in (ord("{"), ord("[")):
            depth = 0
            in_string = False
            escaped = False
            while True:
                value = self.take()
                if value < 0:
                    raise ValueError("JSON 对象未闭合")
                append(value)
                if in_string:
                    if escaped:
                        escaped = False
                    elif value == ord("\\"):
                        escaped = True
                    elif value == ord('"'):
                        in_string = False
                else:
                    if value == ord('"'):
                        in_string = True
                    elif value in (ord("{"), ord("[")):
                        depth += 1
                    elif value in (ord("}"), ord("]")):
                        depth -= 1
                        if depth == 0:
                            break
        elif first == ord('"'):
            append(self.take())
            escaped = False
            while True:
                value = self.take()
                if value < 0:
                    raise ValueError("JSON 字符串未闭合")
                append(value)
                if escaped:
                    escaped = False
                elif value == ord("\\"):
                    escaped = True
                elif value == ord('"'):
                    break
        else:
            while True:
                value = self.peek()
                if value < 0 or value in (0x20, 0x09, 0x0A, 0x0D, ord(","), ord("]"), ord("}")):
                    break
                append(self.take())
            if not out:
                raise ValueError("JSON 值格式无效")
        try:
            return bytes(out).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("预设文件不是有效的 UTF-8 JSON") from exc


def read_preset_document(source, on_entry, *, max_bytes=TRANSFER_DOCUMENT_BYTES,
                         max_entries=MAX_STREAM_ENTRIES):
    """Parse a preset document, calling on_entry(kind, value) per row.

    Only one top-level entry is decoded at a time. Defaults and small unknown
    fields are kept; unknown large fields are skipped with a bounded buffer.
    Returns the defaults mapping.
    """
    if not hasattr(source, "read"):
        try:
            if os.path.getsize(source) > max_bytes:
                raise ValueError("预设文件超过传输上限")
        except OSError as exc:
            raise ValueError("无法读取预设文件") from exc
    stream = JsonStream(source, max_bytes)
    seen = {"presets": False, "fragments": False}
    defaults = {}
    count = {"value": 0}
    wrapped = {"value": False}

    def read_string(limit=4096):
        raw = stream.read_raw(limit)
        value = json.loads(raw)
        if not isinstance(value, str):
            raise ValueError("JSON 字段名格式无效")
        return value

    def read_array(kind):
        if stream.peek() != ord("["):
            if kind == "presets":
                raise ValueError("预设列表格式无效")
            raise ValueError("分类预设需为列表")
        stream.take()
        stream.skip_space()
        if stream.peek() == ord("]"):
            stream.take()
            return
        while True:
            raw = stream.read_raw(MAX_ENTRY_BYTES)
            value = json.loads(raw)
            count["value"] += 1
            if count["value"] > max_entries:
                raise ValueError("预设条目数量超过传输上限")
            on_entry(kind, value)
            stream.skip_space()
            separator = stream.take()
            if separator == ord(","):
                continue
            if separator == ord("]"):
                return
            raise ValueError("预设列表格式无效")

    def read_object(allow_config=True):
        if stream.peek() != ord("{"):
            raise ValueError("预设文档需为对象")
        stream.take()
        stream.skip_space()
        if stream.peek() == ord("}"):
            stream.take()
            return
        while True:
            key = read_string()
            stream.skip_space()
            if stream.take() != ord(":"):
                raise ValueError("JSON 字段缺少冒号")
            stream.skip_space()
            if key in ("presets", "fragments"):
                if wrapped["value"]:
                    stream.read_raw(MAX_UNKNOWN_BYTES)
                elif seen[key]:
                    raise ValueError("预设文档字段重复")
                else:
                    seen[key] = True
                    read_array(key)
            elif key == "defaults":
                if wrapped["value"]:
                    stream.read_raw(MAX_UNKNOWN_BYTES)
                else:
                    value = json.loads(stream.read_raw(MAX_UNKNOWN_BYTES))
                    if not isinstance(value, dict):
                        raise ValueError("默认预设格式无效")
                    defaults.clear()
                    defaults.update(value)
            elif key == "config" and allow_config:
                if seen["presets"] or seen["fragments"] or defaults or wrapped["value"]:
                    raise ValueError("预设配置字段需位于文档开头")
                if stream.peek() != ord("{"):
                    raise ValueError("预设配置格式无效")
                wrapped["value"] = True
                read_object(False)
            else:
                stream.read_raw(MAX_UNKNOWN_BYTES)
            stream.skip_space()
            separator = stream.take()
            if separator == ord(","):
                continue
            if separator == ord("}"):
                return
            raise ValueError("预设文档格式无效")

    try:
        if stream.peek() == ord("["):
            read_array("presets")
        else:
            read_object(True)
        stream.skip_space()
        if stream.peek() >= 0:
            raise ValueError("预设文档结尾存在多余内容")
    finally:
        stream.close()
    if count["value"] == 0:
        raise ValueError("预设文档没有可导入条目")
    return defaults


def write_json_value(out, value):
    out.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def write_preset_document(out, presets, fragments, defaults):
    """Write the document shape used by preset exports, one entry at a time."""
    out.write(b'{"presets":[')
    first = True
    for entry in presets:
        if not first:
            out.write(b",")
        write_json_value(out, entry)
        first = False
    out.write(b'],"fragments":[')
    first = True
    for entry in fragments:
        if not first:
            out.write(b",")
        write_json_value(out, entry)
        first = False
    out.write(b'],"defaults":')
    write_json_value(out, defaults)
    out.write(b"}")


def write_gallery_document(out, items, exported):
    out.write(b'{"exported":')
    write_json_value(out, exported)
    out.write(b',"items":[')
    first = True
    for item in items:
        if not first:
            out.write(b",")
        write_json_value(out, item)
        first = False
    out.write(b"]}")
