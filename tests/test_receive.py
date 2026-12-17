import http.client
import json
import socket
import threading

import pytest

from bench import receive

TOKEN = "s3cret"


@pytest.fixture
def server(tmp_path):
    srv = receive.make_server("127.0.0.1", 0, TOKEN, tmp_path / "inbox", max_bytes=10_000)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def upload(srv, name, body, token=TOKEN, method="PUT", path=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
    headers = {"X-Bench-Token": token} if token is not None else {}
    conn.request(method, path or f"/upload?name={name}", body=body, headers=headers)
    resp = conn.getresponse()
    data = json.loads(resp.read() or b"{}")
    conn.close()
    return resp.status, data


def leftovers(srv):
    return sorted(p.name for p in srv.out_dir.iterdir())


GOOD = b'{"item_id": "mmlu-1", "output_text": "B"}\n{"item_id": "mmlu-2", "output_text": "\xc3\xa9"}\n'


def test_good_jsonl_upload(server):
    status, data = upload(server, "run-1.jsonl", GOOD)
    assert status == 201 and data == {"bytes": len(GOOD), "lines": 2}
    assert (server.out_dir / "run-1.jsonl").read_bytes() == GOOD
    assert leftovers(server) == ["run-1.jsonl"]


def test_post_json_and_replace(server):
    assert upload(server, "run-1.meta.json", b'{"a": 1}', method="POST")[0] == 201
    status, data = upload(server, "run-1.meta.json", b'{"a": 2}\n', method="POST")
    assert status == 201 and data["lines"] == 1
    assert json.loads((server.out_dir / "run-1.meta.json").read_text()) == {"a": 2}


@pytest.mark.parametrize("token", [None, "", "wrong"])
def test_bad_token_401(server, token):
    assert upload(server, "run-1.jsonl", GOOD, token=token)[0] == 401
    assert leftovers(server) == []


@pytest.mark.parametrize("name", ["..%2Fx.jsonl", "a%20b.jsonl", ".hidden", "..", ""])
def test_bad_name_400(server, name):
    assert upload(server, name, GOOD)[0] == 400
    assert leftovers(server) == []


def test_invalid_jsonl_line_400_and_no_file(server):
    status, data = upload(server, "run-1.jsonl", b'{"ok": 1}\n{not json}\n')
    assert status == 400 and "line 2" in data["error"]
    assert leftovers(server) == []


def test_bad_upload_keeps_previous_file(server):
    assert upload(server, "run-1.jsonl", GOOD)[0] == 201
    assert upload(server, "run-1.jsonl", b"\xff\xfe\n")[0] == 400
    assert (server.out_dir / "run-1.jsonl").read_bytes() == GOOD
    assert leftovers(server) == ["run-1.jsonl"]


def test_too_large_413(server):
    assert upload(server, "big.jsonl", b"{}\n" * 5000)[0] == 413
    assert leftovers(server) == []


def test_wrong_path_404(server):
    assert upload(server, None, GOOD, path="/other?name=x.jsonl")[0] == 404


def test_missing_content_length_400(server):
    with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=5) as s:
        s.sendall(f"PUT /upload?name=x.jsonl HTTP/1.1\r\nHost: x\r\nX-Bench-Token: {TOKEN}\r\n"
                  "Connection: close\r\n\r\n".encode())
        reply = s.recv(4096).decode()
    assert reply.startswith("HTTP/1.0 400") or reply.startswith("HTTP/1.1 400")
    assert leftovers(server) == []


def test_short_body_400(server):
    with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=5) as s:
        s.sendall(f"PUT /upload?name=x.jsonl HTTP/1.1\r\nHost: x\r\nX-Bench-Token: {TOKEN}\r\n"
                  "Content-Length: 100\r\n\r\n{}\n".encode())
        s.shutdown(socket.SHUT_WR)
        reply = s.recv(4096).decode()
    assert " 400 " in reply.splitlines()[0]
    assert leftovers(server) == []


def test_empty_token_refused():
    with pytest.raises(ValueError):
        receive.make_server("127.0.0.1", 0, "", "/tmp/unused")


ODD_SEPARATORS = "a b c\x85d\x0be\x1cf"


def test_jsonl_with_unicode_line_separators_in_strings_201(server):
    # json.dumps(ensure_ascii=False) and Dart's jsonEncode write these raw inside strings.
    rows = [{"item_id": "mmlu-1", "output_text": ODD_SEPARATORS}, {"item_id": "mmlu-2", "output_text": "B"}]
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    status, data = upload(server, "run-1.jsonl", body)
    assert status == 201 and data["lines"] == 2


def test_count_lines_splits_on_newline_only(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text(json.dumps({"t": ODD_SEPARATORS}, ensure_ascii=False) + "\r\n\n{}\n", encoding="utf-8")
    assert receive.count_lines(path, "x.jsonl") == 2


@pytest.mark.parametrize("name", ["run.jsonl%0A", "run.jsonl%0D", "run%0A.jsonl"])
def test_name_with_newline_400(server, name):
    status, data = upload(server, name, b"not json at all")
    assert status == 400 and "invalid file name" in data["error"]
    assert leftovers(server) == []


def raw_request(srv, head, body=b"", timeout=5):
    with socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=timeout) as s:
        s.sendall(head + body)
        return s.recv(4096)


@pytest.mark.parametrize("length", [b"\xb2", b"\xd9\xa3", b"-1", b"1e3", b""])
def test_non_ascii_or_bad_content_length_400(server, length):
    reply = raw_request(server, b"PUT /upload?name=x.jsonl HTTP/1.1\r\nHost: x\r\nX-Bench-Token: " + TOKEN.encode()
                        + b"\r\nContent-Length: " + length + b"\r\nConnection: close\r\n\r\n")
    assert b" 400 " in reply.split(b"\r\n")[0]
    assert b"Content-Length" in reply
    assert leftovers(server) == []


def test_stalled_upload_times_out_408_and_cleans_up(tmp_path):
    srv = receive.make_server("127.0.0.1", 0, TOKEN, tmp_path / "inbox", timeout=0.5)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        # Half the body, then silence with the connection still open (phone dropped off Wi-Fi).
        reply = raw_request(srv, f"PUT /upload?name=x.jsonl HTTP/1.1\r\nHost: x\r\nX-Bench-Token: {TOKEN}\r\n"
                                 "Content-Length: 100\r\n\r\n".encode(), b'{"a": 1}\n')
        assert b" 408 " in reply.split(b"\r\n")[0]
        assert leftovers(srv) == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_default_timeout_is_set():
    assert receive.Handler.timeout == 60


def test_stale_tmp_files_removed_at_startup(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / ".upload-abc123.tmp").write_bytes(b"partial")
    (inbox / "run-1.jsonl").write_bytes(GOOD)
    srv = receive.make_server("127.0.0.1", 0, TOKEN, inbox)
    try:
        assert srv.stale_tmp_removed == [".upload-abc123.tmp"]
        assert sorted(p.name for p in inbox.iterdir()) == ["run-1.jsonl"]
    finally:
        srv.server_close()
