"""Download tests use a fake HTTP stream, so they need no internet."""
import pytest

from novarec.data import download as dl

LINES = [f'{{"id": {i}}}'.encode() for i in range(10)]
BODY = b"\n".join(LINES) + b"\n"


class FakeResponse:
    def __init__(self, body, status=200):
        self.body, self.status_code, self.headers = body, status, {"Content-Length": str(len(body))}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def raise_for_status(self):
        pass

    def iter_lines(self, chunk_size=None):
        yield from self.body.split(b"\n")

    def iter_content(self, chunk_size=None):
        for i in range(0, len(self.body), 7):  # tiny chunks to exercise the loop
            yield self.body[i : i + 7]


def test_sample_stops_after_n_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(dl.requests, "get", lambda *a, **k: FakeResponse(BODY))
    dest = tmp_path / "x.sample.jsonl"
    assert dl.download_sample("http://x", dest, 3) == 3
    assert dest.read_bytes() == b"\n".join(LINES[:3]) + b"\n"
    assert not (tmp_path / "x.sample.jsonl.part").exists()


def test_full_download_writes_whole_file(tmp_path, monkeypatch):
    monkeypatch.setattr(dl.requests, "get", lambda *a, **k: FakeResponse(BODY))
    dest = tmp_path / "x.jsonl"
    dl.download_full("http://x", dest)
    assert dest.read_bytes() == BODY


def test_resume_sends_range_and_appends(tmp_path, monkeypatch):
    dest = tmp_path / "x.jsonl"
    part = tmp_path / "x.jsonl.part"
    part.write_bytes(BODY[:20])  # pretend an earlier run stopped here
    seen = {}

    def fake_get(url, headers=None, **k):
        seen.update(headers or {})
        return FakeResponse(BODY[20:], status=206)

    monkeypatch.setattr(dl.requests, "get", fake_get)
    dl.download_full("http://x", dest, resume=True)
    assert seen["Range"] == "bytes=20-"
    assert dest.read_bytes() == BODY


def test_resume_restarts_if_server_ignores_range(tmp_path, monkeypatch):
    dest = tmp_path / "x.jsonl"
    (tmp_path / "x.jsonl.part").write_bytes(b"junk")
    monkeypatch.setattr(dl.requests, "get", lambda *a, **k: FakeResponse(BODY, status=200))
    dl.download_full("http://x", dest, resume=True)
    assert dest.read_bytes() == BODY


def test_short_download_is_not_finalised(tmp_path, monkeypatch):
    class Short(FakeResponse):
        def iter_content(self, chunk_size=None):
            yield self.body[:5]  # connection "dropped" early

    monkeypatch.setattr(dl.requests, "get", lambda *a, **k: Short(BODY))
    dest = tmp_path / "x.jsonl"
    with pytest.raises(OSError):
        dl.download_full("http://x", dest)
    assert not dest.exists()


def test_file_url():
    u = dl.file_url("raw/review_categories/A.jsonl")
    assert u.endswith("/resolve/main/raw/review_categories/A.jsonl") and "McAuley-Lab" in u
