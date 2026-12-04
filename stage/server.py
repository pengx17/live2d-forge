#!/usr/bin/env python3
"""No-cache static HTTP server with proper WASM MIME type for Route B Live2D stage."""

import http.server
import os
import sys
from pathlib import Path


class NoCacheWasmHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".p2lrt": "application/octet-stream",
        ".k2d": "application/octet-stream",
        ".json": "application/json; charset=utf-8",
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, must-revalidate")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def log_message(self, fmt: str, *args) -> None:
        pass


def main() -> None:
    port = int(os.environ.get("PORT", sys.argv[1] if len(sys.argv) > 1 else "8798"))
    root = Path(__file__).resolve().parent
    os.chdir(root)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), NoCacheWasmHandler)
    print(f"Route B Live2D stage serving {root} on http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
