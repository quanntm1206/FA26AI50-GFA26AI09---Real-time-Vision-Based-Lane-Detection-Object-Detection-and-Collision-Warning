from __future__ import annotations

import io
import socket
import threading

import pytest

from adas_baselines.app.protocol import MessageReader, ProtocolError, encode, read_message


def test_round_trip():
    msg = encode({"type": "hello", "session": "s", "seq": 1, "t_ns": 123}, b"abc")
    header, payload = read_message(io.BytesIO(msg))
    assert header["type"] == "hello"
    assert payload == b"abc"


def test_bad_magic_raises():
    with pytest.raises(ProtocolError):
        read_message(io.BytesIO(b"XXXX" + b"\x00" * 8))


def test_eof_returns_none():
    assert read_message(io.BytesIO(b"")) is None


def test_partial_reads_socketpair():
    a, b = socket.socketpair()
    payload = encode({"type": "frame", "session": "s", "seq": 2, "t_ns": 1, "frame_id": 0, "w": 1, "h": 1}, b"jpeg")
    # send in tiny chunks
    def sender():
        view = memoryview(payload)
        i = 0
        while i < len(payload):
            n = min(3, len(payload) - i)
            a.sendall(view[i : i + n])
            i += n
        a.close()

    t = threading.Thread(target=sender)
    t.start()
    reader = MessageReader(b)
    got = reader.read()
    t.join()
    b.close()
    assert got is not None
    header, body = got
    assert header["type"] == "frame"
    assert body == b"jpeg"
    assert reader.read() is None
