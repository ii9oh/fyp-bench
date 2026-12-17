"""Receive result files uploaded by the FYP Bench app over the LAN (stdlib only).

PUT or POST /upload?name=<file> with an X-Bench-Token header and a Content-Length.
The file is written to a temp file in --out, checked (UTF-8; every line of a .jsonl and
the whole of a .json must parse), then moved into place with os.replace, so a partial
upload never leaves a partial file. Replies 201 {"bytes": n, "lines": k}.
Errors: 400 bad request, 401 bad token, 404 wrong path, 408 upload stalled (no bytes for
--timeout seconds), 413 too large, 500 disk error. Stale .upload-*.tmp files left by a
killed receiver are removed at startup.

Usage: python -m bench.receive --port 8765 --token T --out results/app_inbox/
Put the printed URL and the token in plan.json (receiver_url, receiver_token).
"""
import argparse
import hmac
import json
import os
import re
import secrets
import socket
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from bench.jsonl import nonempty_lines

ROOT = Path(__file__).resolve().parent.parent
NAME_RE = re.compile(r"[A-Za-z0-9._-]+")  # used with fullmatch: `$` would allow a trailing "\n"
LENGTH_RE = re.compile(r"[0-9]+")  # ASCII only: str.isdigit() accepts "²", which int() rejects
TMP_PREFIX, TMP_SUFFIX = ".upload-", ".tmp"
CHUNK = 1 << 20


class UploadError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def lan_ip():
    """This Mac's address on the LAN (no packet is sent), or 127.0.0.1."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def check_name(name):
    if not name or not NAME_RE.fullmatch(name) or name.startswith("."):
        raise UploadError(400, f"invalid file name {name!r}")
    return name


def count_lines(path, name):
    """Non-empty lines of the file; raises UploadError if the content is invalid."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise UploadError(400, "file is not UTF-8") from None
    lines = nonempty_lines(text)
    try:
        if name.endswith(".jsonl"):
            for n, line in lines:
                json.loads(line)
        elif name.endswith(".json"):
            json.loads(text)
    except json.JSONDecodeError as e:
        where = f"line {n}" if name.endswith(".jsonl") else "file"
        raise UploadError(400, f"invalid JSON at {where}: {e}") from None
    return len(lines)


class Handler(BaseHTTPRequestHandler):
    server_version = "fyp-bench-receive/1"
    # Seconds a socket read may block. Without it a phone that drops off Wi-Fi mid-upload
    # (no FIN/RST) holds a thread and its temp file forever. make_server overrides it.
    timeout = 60

    def do_PUT(self):
        self._upload()

    def do_POST(self):
        self._upload()

    def _reply(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _upload(self):
        tmp = None
        try:
            url = urlsplit(self.path)
            if url.path != "/upload":
                raise UploadError(404, "use /upload?name=<file>")
            token = self.headers.get("X-Bench-Token", "")
            if not hmac.compare_digest(token.encode(), self.server.token.encode()):
                raise UploadError(401, "bad or missing X-Bench-Token")
            names = parse_qs(url.query).get("name", [])
            if len(names) != 1:
                raise UploadError(400, "exactly one name= parameter required")
            name = check_name(names[0])
            length = self.headers.get("Content-Length")
            if length is None or not LENGTH_RE.fullmatch(length):
                raise UploadError(400, "Content-Length required")
            length = int(length)
            if length > self.server.max_bytes:
                raise UploadError(413, f"{length} bytes > limit {self.server.max_bytes}")

            out_dir = self.server.out_dir
            fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=TMP_PREFIX, suffix=TMP_SUFFIX)
            remaining = length
            with os.fdopen(fd, "wb") as f:
                while remaining:
                    chunk = self.rfile.read(min(CHUNK, remaining))
                    if not chunk:
                        raise UploadError(400, f"body ended {remaining} bytes short of Content-Length")
                    f.write(chunk)
                    remaining -= len(chunk)
                f.flush()
                os.fsync(f.fileno())
            lines = count_lines(tmp, name)
            os.replace(tmp, out_dir / name)
            tmp = None
            self.log_message("saved %s (%d bytes, %d lines)", name, length, lines)
            self._reply(201, {"bytes": length, "lines": lines})
        except UploadError as e:
            # The body may be unread; don't reuse the connection.
            self.close_connection = True
            self.log_message("rejected %s: %d %s", self.path, e.status, e)
            self._reply(e.status, {"error": str(e)})
        except TimeoutError:
            self.close_connection = True
            self.log_message("stalled %s: no data for %ss", self.path, self.timeout)
            try:
                self._reply(408, {"error": f"upload stalled: no data for {self.timeout}s"})
            except OSError:
                pass
        except OSError as e:
            self.close_connection = True
            self.log_message("failed %s: %s", self.path, e)
            self._reply(500, {"error": str(e)})
        finally:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)


def remove_stale_tmp(out_dir):
    """Delete .upload-*.tmp files a killed receiver left behind; returns their names."""
    removed = []
    for path in Path(out_dir).glob(f"{TMP_PREFIX}*{TMP_SUFFIX}"):
        path.unlink(missing_ok=True)
        removed.append(path.name)
    return sorted(removed)


def make_server(host, port, token, out_dir, max_bytes=1 << 30, timeout=Handler.timeout):
    """A ready (not yet serving) receiver; port 0 picks a free port.

    `timeout` is how long (seconds) a socket read may block before the upload is dropped.
    """
    if not token:
        raise ValueError("token must not be empty")
    handler = type("Handler", (Handler,), {"timeout": timeout})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    server.token = token
    server.out_dir = Path(out_dir)
    server.out_dir.mkdir(parents=True, exist_ok=True)
    server.stale_tmp_removed = remove_stale_tmp(server.out_dir)
    server.max_bytes = max_bytes
    return server


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--token", default=os.environ.get("FYP_BENCH_TOKEN"), help="default: $FYP_BENCH_TOKEN, else random")
    p.add_argument("--out", default=ROOT / "results" / "app_inbox")
    p.add_argument("--max-mb", type=int, default=1024, help="largest accepted upload")
    p.add_argument("--timeout", type=float, default=Handler.timeout,
                   help="seconds without data before a stalled upload is dropped")
    args = p.parse_args()

    token = args.token or secrets.token_urlsafe(16)
    server = make_server(args.host, args.port, token, args.out, args.max_mb << 20, args.timeout)
    if server.stale_tmp_removed:
        print(f"removed {len(server.stale_tmp_removed)} stale temp file(s) from an earlier receiver")
    port = server.server_address[1]
    print(f"receiver_url:   http://{lan_ip()}:{port}/upload")
    print(f"receiver_token: {token}")
    print(f"saving to {Path(args.out).resolve()}  (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
