"""Serve one local preview file to the Colab output iframe, with range seeking."""
from __future__ import annotations

import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def serve(path):
    class Preview(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.respond(body=True)

        def do_HEAD(self):
            self.respond(body=False)

        def respond(self, *, body):
            if self.path == "/":
                html = (b'<!doctype html><meta charset="utf-8"><title>Video2X preview</title>'
                        b'<video controls style="max-width:100%;max-height:90vh" src="video.mp4"></video>')
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                if body:
                    self.wfile.write(html)
                return
            if self.path != "/video.mp4":
                self.send_error(404)
                return
            with path.open("rb") as file:
                size = file.seek(0, 2)
                start, end = 0, size - 1
                requested = self.headers.get("Range")
                if requested:
                    match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
                    if not match or not any(match.groups()):
                        self.send_error(416)
                        return
                    left, right = match.groups()
                    if left:
                        start = int(left)
                        if right:
                            end = min(end, int(right))
                    else:
                        start = max(0, size - int(right))
                    if start > end:
                        self.send_error(416)
                        return
                self.send_response(206 if requested else 200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(end - start + 1))
                if requested:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                if body:
                    file.seek(start)
                    remaining = end - start + 1
                    try:
                        while remaining:
                            block = file.read(min(remaining, 1024**2))
                            if not block:
                                break
                            self.wfile.write(block)
                            remaining -= len(block)
                    except (BrokenPipeError, ConnectionResetError):
                        pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Preview)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
