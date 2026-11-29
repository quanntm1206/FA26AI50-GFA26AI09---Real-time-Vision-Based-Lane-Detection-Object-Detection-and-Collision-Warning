"""ADAS TCP wire protocol: framed JSON header + binary payload."""
from __future__ import annotations

import json
import struct

MAGIC = b"ADAS"
HEADER_LEN_MAX = 1 << 20  # 1 MB
PAYLOAD_LEN_MAX = 16 << 20  # 16 MB
_HDR = struct.Struct(">II")  # header_len, payload_len


class ProtocolError(Exception):
    """Malformed ADAS message."""


def encode(header: dict, payload: bytes = b"") -> bytes:
    raw = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return MAGIC + _HDR.pack(len(raw), len(payload)) + raw + payload


def _read_exact(sock_or_file, n: int) -> bytes | None:
    """Read exactly n bytes; return None on clean EOF before any data."""
    if n == 0:
        return b""
    buf = bytearray()
    while len(buf) < n:
        if hasattr(sock_or_file, "recv"):
            chunk = sock_or_file.recv(n - len(buf))
        else:
            chunk = sock_or_file.read(n - len(buf))
        if chunk is None:
            break
        if not chunk:
            if not buf:
                return None
            raise ProtocolError(f"truncated read: got {len(buf)} of {n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def read_message(sock_or_file) -> tuple[dict, bytes] | None:
    """Read one ADAS message. None on clean EOF; ProtocolError on corrupt framing."""
    magic = _read_exact(sock_or_file, 4)
    if magic is None:
        return None
    if magic != MAGIC:
        raise ProtocolError(f"bad magic: {magic!r}")
    lens = _read_exact(sock_or_file, 8)
    if lens is None:
        raise ProtocolError("EOF after magic")
    header_len, payload_len = _HDR.unpack(lens)
    if header_len > HEADER_LEN_MAX:
        raise ProtocolError(f"header_len {header_len} > {HEADER_LEN_MAX}")
    if payload_len > PAYLOAD_LEN_MAX:
        raise ProtocolError(f"payload_len {payload_len} > {PAYLOAD_LEN_MAX}")
    header_raw = _read_exact(sock_or_file, header_len)
    if header_raw is None:
        raise ProtocolError("EOF in header")
    payload = _read_exact(sock_or_file, payload_len)
    if payload is None:
        raise ProtocolError("EOF in payload")
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"bad header JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ProtocolError("header must be a JSON object")
    return header, payload


class MessageReader:
    """Buffered ADAS message reader over a socket (handles partial TCP reads)."""

    def __init__(self, sock) -> None:
        self._sock = sock
        self._buf = bytearray()
        self._closed = False

    def _fill(self, need: int) -> bool:
        while len(self._buf) < need:
            try:
                chunk = self._sock.recv(max(65536, need - len(self._buf)))
            except OSError:
                self._closed = True
                return False
            if not chunk:
                self._closed = True
                return False
            self._buf.extend(chunk)
        return True

    def read(self) -> tuple[dict, bytes] | None:
        if not self._fill(4):
            if not self._buf:
                return None
            raise ProtocolError("truncated framing")
        magic = bytes(self._buf[:4])
        if magic != MAGIC:
            raise ProtocolError(f"bad magic: {magic!r}")
        if not self._fill(12):
            raise ProtocolError("truncated after magic")
        header_len, payload_len = _HDR.unpack(bytes(self._buf[4:12]))
        if header_len > HEADER_LEN_MAX:
            raise ProtocolError(f"header_len {header_len} > {HEADER_LEN_MAX}")
        if payload_len > PAYLOAD_LEN_MAX:
            raise ProtocolError(f"payload_len {payload_len} > {PAYLOAD_LEN_MAX}")
        total = 12 + header_len + payload_len
        if not self._fill(total):
            raise ProtocolError("truncated message body")
        header_raw = bytes(self._buf[12 : 12 + header_len])
        payload = bytes(self._buf[12 + header_len : total])
        del self._buf[:total]
        try:
            header = json.loads(header_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProtocolError(f"bad header JSON: {exc}") from exc
        if not isinstance(header, dict):
            raise ProtocolError("header must be a JSON object")
        return header, payload
