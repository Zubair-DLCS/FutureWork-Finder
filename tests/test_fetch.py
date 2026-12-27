import pytest
from futurework import fetch


def test_private_address_refused(tmp_path):
    with pytest.raises(ValueError):
        fetch.download("http://127.0.0.1/a.pdf", tmp_path)


class Reply:
    is_redirect = False

    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, size):
        yield self.body


def test_arxiv_link_and_pdf_check(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(fetch, "_check", seen.append)
    monkeypatch.setattr(fetch.requests, "get", lambda *a, **k: Reply(b"%PDF-1.7 x"))
    assert fetch.download("https://arxiv.org/abs/1234.5678", tmp_path).name == "1234.5678.pdf"
    assert seen == ["https://arxiv.org/pdf/1234.5678"]
    monkeypatch.setattr(fetch.requests, "get", lambda *a, **k: Reply(b"<html>"))
    with pytest.raises(ValueError):
        fetch.download("https://example.org/login", tmp_path)
