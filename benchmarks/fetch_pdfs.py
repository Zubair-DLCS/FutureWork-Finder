"""Download the fixed 200-paper subset. Keep PDFs local."""
import sys
import time
from pathlib import Path

import requests

from .fws import corpus


def fetch(key, folder):
    target = folder / (key + ".pdf")
    if target.exists():
        return
    try:
        response = requests.get(f"https://aclanthology.org/{key.upper()}.pdf", timeout=22)
        if response.content.startswith(b"%PDF"):
            target.write_bytes(response.content)
        else:
            print(key, response.status_code, flush=True)
    except requests.RequestException as exc:
        print(key, type(exc).__name__, flush=True)
    time.sleep(1)


if __name__ == "__main__":
    folder = Path(sys.argv[2])
    folder.mkdir(exist_ok=True, parents=True)
    for key in list(corpus(sys.argv[1]))[:200]:
        fetch(key, folder)
