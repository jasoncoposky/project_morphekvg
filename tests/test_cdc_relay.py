#!/usr/bin/env python3
"""Regression tests for morphe_cdc_relay JSON envelope parsing and sanitization."""

import ctypes
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_http(url: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = exc
            time.sleep(0.05)
    raise RuntimeError(f"Timed out waiting for {url}: {last_err}")


def fetch_recent(http_port: int) -> list:
    url = f"http://127.0.0.1:{http_port}/api/cdc/recent"
    with urllib.request.urlopen(url, timeout=2.0) as resp:
        raw = resp.read().decode("utf-8")
    assert "\r" not in raw, f"CR found in /api/cdc/recent: {raw!r}"
    data = json.loads(raw)
    assert isinstance(data, list), f"expected list, got {type(data)}"
    return data


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: test_cdc_relay.py <morphe_cdc_relay_bin>", file=sys.stderr)
        return 2
    relay_bin = sys.argv[1]
    http_port = pick_free_port()
    zmq_port = pick_free_port()

    lib = ctypes.CDLL("libzmq.so.5")
    lib.zmq_ctx_new.restype = ctypes.c_void_p
    lib.zmq_socket.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.zmq_socket.restype = ctypes.c_void_p
    lib.zmq_setsockopt.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    lib.zmq_connect.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.zmq_send.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.zmq_close.argtypes = [ctypes.c_void_p]
    lib.zmq_ctx_term.argtypes = [ctypes.c_void_p]

    proc = subprocess.Popen(
        [
            relay_bin,
            "--sub-bind",
            f"tcp://127.0.0.1:{zmq_port}",
            "--host",
            "127.0.0.1",
            "--port",
            str(http_port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    ctx = None
    pub = None
    try:
        wait_for_http(f"http://127.0.0.1:{http_port}/api/cdc/recent")

        ctx = lib.zmq_ctx_new()
        pub = lib.zmq_socket(ctx, 1)  # ZMQ_PUB
        linger = ctypes.c_int(200)
        lib.zmq_setsockopt(pub, 17, ctypes.byref(linger), ctypes.sizeof(linger))
        rc = lib.zmq_connect(pub, f"tcp://127.0.0.1:{zmq_port}".encode("utf-8"))
        assert rc == 0, f"zmq_connect failed: {rc}"
        time.sleep(0.15)

        def send_frame(topic: bytes, payload: bytes) -> None:
            r1 = lib.zmq_send(pub, topic, len(topic), 2)  # ZMQ_SNDMORE
            assert r1 == len(topic), f"frame 0 send failed: {r1}"
            r2 = lib.zmq_send(pub, payload, len(payload), 0)
            assert r2 == len(payload), f"frame 1 send failed: {r2}"

        # 1. Valid Telos CDC JSON envelope
        send_frame(
            b"graph.kv.put.telos:z3:result:demo_mod",
            json.dumps({
                "seq": 1,
                "op": "kv_put",
                "hlc": {"wall": 1735520000000, "logical": 1, "node": 1},
                "key": "telos:z3:result:demo_mod",
                "payload": {"nodeId": "mod:demo_mod", "status": "verified", "vcCount": 42},
            }).encode("utf-8"),
        )

        # 2. Empty JSON object {} -> must survive valid JSON with authoritative fields
        send_frame(b"graph.kv.put.telos:empty", b"{}")

        # 3. Spoofed relay_id/topic + SSE injection in op
        send_frame(
            b"graph.kv.put.telos:spoof",
            b'{"relay_id":999999,"topic":"evil.topic","op":"bad\\ndata: injected\\n\\n","key":"k"}',
        )

        # 4. Malformed / truncated JSON -> must fall back safely to op="raw"
        send_frame(b"graph.kv.put.telos:malformed", b'{"seq":1,"unterminated')

        # 5. Pure non-alnum op -> must fall back to default "kv_put"
        send_frame(b"graph.kv.put.telos:badop", b'{"op":"\\n\\r :","key":"k2"}')

        # Wait until all 5 events are captured
        events = []
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            events = fetch_recent(http_port)
            if len(events) >= 5:
                break
            time.sleep(0.05)

        assert len(events) == 5, f"expected 5 events, got {len(events)}: {events}"

        # Verify event 1: valid Telos JSON envelope preserved with authoritative relay_id & topic
        e0 = events[0]
        assert e0["relay_id"] == 1
        assert e0["topic"] == "graph.kv.put.telos:z3:result:demo_mod"
        assert e0["op"] == "kv_put"
        assert e0["key"] == "telos:z3:result:demo_mod"
        assert e0["payload"]["vcCount"] == 42

        # Verify event 2: empty {} gets valid relay_id, topic, default op
        e1 = events[1]
        assert e1["relay_id"] == 2
        assert e1["topic"] == "graph.kv.put.telos:empty"
        assert e1["op"] == "kv_put"

        # Verify event 3: spoofed relay_id/topic overwritten and unsafe op sanitized
        e2 = events[2]
        assert e2["relay_id"] == 3, f"relay_id spoofed: {e2}"
        assert e2["topic"] == "graph.kv.put.telos:spoof", f"topic spoofed: {e2}"
        assert all(c.isalnum() or c in "_.-" for c in e2["op"]) and 1 <= len(e2["op"]) <= 32, f"unsafe op: {e2}"
        assert "\n" not in json.dumps(e2) and "\r" not in json.dumps(e2)

        # Verify event 4: malformed JSON falls back to raw envelope
        e3 = events[3]
        assert e3["relay_id"] == 4
        assert e3["topic"] == "graph.kv.put.telos:malformed"
        assert e3["op"] == "raw"
        assert set(e3.keys()) == {"relay_id", "topic", "op"}

        # Verify event 5: pure non-alnum op falls back to "kv_put"
        e4 = events[4]
        assert e4["relay_id"] == 5
        assert e4["topic"] == "graph.kv.put.telos:badop"
        assert e4["op"] == "kv_put"

        print("test_cdc_relay: 5/5 cases PASS")
        return 0
    finally:
        if pub is not None:
            lib.zmq_close(pub)
        if ctx is not None:
            lib.zmq_ctx_term(ctx)
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)


if __name__ == "__main__":
    sys.exit(main())
