"""Download papers from PDF links."""
import ipaddress
import re
import socket
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import requests

MAX_BYTES = 50 * 1024 * 1024


def is_url(text):
    return str(text).lower().startswith(("http://", "https://"))


def _check(url):
    """Refuse non-web links and private addresses (basic guard for hosted use)."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Only http and https links are supported.")
    for info in socket.getaddrinfo(parts.hostname, None):
        if not ipaddress.ip_address(info[4][0].split("%")[0]).is_global:
            raise ValueError("Links to private or local addresses are not allowed.")


def download(url, folder):
    url = re.sub(r"^(https?://(?:www\.)?arxiv\.org)/abs/", r"\1/pdf/", url.strip())
    for _ in range(6):  # follow redirects by hand so each one is checked
        _check(url)
        with requests.get(url, stream=True, timeout=30, allow_redirects=False,
                          headers={"User-Agent": "FutureWork-Finder"}) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["Location"])
                continue
            response.raise_for_status()
            data = bytearray()
            for chunk in response.iter_content(65536):
                data += chunk
                if len(data) > MAX_BYTES:
                    raise ValueError("The file is larger than 50 MB.")
        if b"%PDF-" not in data[:1024]:
            raise ValueError("The link did not return a PDF (it may be a web or login page).")
        name = re.sub(r"[^\w.-]+", "_", unquote(urlsplit(url).path.rstrip("/").split("/")[-1]))[:80] or "paper"
        if not name.lower().endswith(".pdf"):
            name += ".pdf"
        path = Path(folder, name)
        path.write_bytes(data)
        return path
    raise ValueError("Too many redirects.")
