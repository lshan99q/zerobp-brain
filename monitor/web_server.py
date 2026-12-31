"""Read-only HTTP + SSE server for :8088 LivingBrain EEG & Dream Observatory.

Strictly read-only: only GET/HEAD endpoints exist; no command, text, or action
injection into the brain is possible.
"""

from __future__ import annotations

import json
import mimetypes
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from daemon.telemetry_store import TelemetryStore

STATIC_DIR = Path(__file__).resolve().parent / 'static'


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _make_handler(store: TelemetryStore, stop_event: threading.Event):
    class ReadOnlyMonitorHandler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return  # keep daemon stdout clean

        def _reject_mutation(self) -> None:
            body = json.dumps({'error': 'Read-only observatory: mutations are forbidden'}).encode('utf-8')
            self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
            self.send_header('Allow', 'GET, HEAD')
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            self._reject_mutation()

        def do_PUT(self) -> None:  # noqa: N802
            self._reject_mutation()

        def do_DELETE(self) -> None:  # noqa: N802
            self._reject_mutation()

        def do_PATCH(self) -> None:  # noqa: N802
            self._reject_mutation()

        def _send_bytes(self, status: int, content_type: str, data: bytes, *, head_only: bool = False) -> None:
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            if not head_only:
                self.wfile.write(data)

        def _serve_static(self, rel_name: str, *, head_only: bool = False) -> None:
            try:
                target = (STATIC_DIR / rel_name).resolve()
                static_root = STATIC_DIR.resolve()
                if static_root not in target.parents and target != static_root:
                    self._send_bytes(HTTPStatus.FORBIDDEN, 'text/plain; charset=utf-8', b'Forbidden', head_only=head_only)
                    return
                if not target.is_file():
                    self._send_bytes(HTTPStatus.NOT_FOUND, 'text/plain; charset=utf-8', b'Not Found', head_only=head_only)
                    return
                mime, _ = mimetypes.guess_type(str(target))
                ctype = mime or 'application/octet-stream'
                if ctype.startswith('text/') or ctype in ('application/javascript', 'application/json'):
                    ctype += '; charset=utf-8'
                self._send_bytes(HTTPStatus.OK, ctype, target.read_bytes(), head_only=head_only)
            except Exception:
                self._send_bytes(HTTPStatus.INTERNAL_SERVER_ERROR, 'text/plain; charset=utf-8', b'Internal Error', head_only=head_only)

        def _serve_sse(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'keep-alive')
            self.end_headers()
            last_ver = -1
            try:
                while not stop_event.is_set():
                    snap = store.snapshot(include_history=True, include_images=True)
                    if snap['version'] != last_ver or last_ver < 0:
                        last_ver = snap['version']
                        payload = json.dumps(snap, separators=(',', ':')).encode('utf-8')
                        self.wfile.write(b'event: snapshot\ndata: ' + payload + b'\n\n')
                        self.wfile.flush()
                    else:
                        self.wfile.write(b': keepalive\n\n')
                        self.wfile.flush()
                    stop_event.wait(0.25)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def _handle_read(self, *, head_only: bool = False) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ('/', '/index.html'):
                self._serve_static('index.html', head_only=head_only)
                return
            if path.startswith('/static/'):
                self._serve_static(path[len('/static/'):], head_only=head_only)
                return
            if path == '/healthz':
                snap = store.snapshot(include_history=False, include_images=False)
                body = json.dumps({
                    'ok': True,
                    'readonly': True,
                    'tick': snap['latest']['tick'],
                    'is_dreaming': snap['latest']['is_dreaming'],
                }).encode('utf-8')
                self._send_bytes(HTTPStatus.OK, 'application/json; charset=utf-8', body, head_only=head_only)
                return
            if path == '/api/snapshot':
                snap = store.snapshot(include_history=True, include_images=True)
                body = json.dumps(snap, separators=(',', ':')).encode('utf-8')
                self._send_bytes(HTTPStatus.OK, 'application/json; charset=utf-8', body, head_only=head_only)
                return
            if path == '/api/events' and not head_only:
                self._serve_sse()
                return
            self._send_bytes(HTTPStatus.NOT_FOUND, 'text/plain; charset=utf-8', b'Not Found', head_only=head_only)

        def do_GET(self) -> None:  # noqa: N802
            self._handle_read(head_only=False)

        def do_HEAD(self) -> None:  # noqa: N802
            self._handle_read(head_only=True)

    return ReadOnlyMonitorHandler


class ReadOnlyMonitorServer:
    def __init__(self, host: str, port: int, store: TelemetryStore) -> None:
        self.host = host
        self.port = int(port)
        self.store = store
        self._stop_event = threading.Event()
        self._httpd: Optional[_ReusableThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        handler = _make_handler(self.store, self._stop_event)
        self._httpd = _ReusableThreadingHTTPServer((self.host, self.port), handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={'poll_interval': 0.25},
            name='zerobp-monitor-http',
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
