"""Exercise the real batch file from outside a checkout with spaces in its path."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def launch(folder, port):
    env = dict(os.environ, STREAMLIT_SERVER_HEADLESS="true",
               STREAMLIT_SERVER_PORT=str(port), PYTHONUTF8="1")
    url = f"http://localhost:{port}"
    process = subprocess.Popen(['cmd.exe', '/d', '/c', str(folder / 'Start-Windows.cmd')],
                               cwd=folder.parent, env=env, stdin=subprocess.DEVNULL)
    try:
        until = time.monotonic() + 300
        while time.monotonic() < until:
            if process.poll() is not None:
                raise RuntimeError(f"Launcher exited early: {process.returncode}")
            try:
                with urlopen(url + '/_stcore/health', timeout=2) as response:
                    if response.read().strip() != b'ok':
                        continue
                with urlopen(url, timeout=3) as response:
                    assert b'<html' in response.read().lower()
                print(f"Streamlit healthy on {url}", flush=True)
                return
            except OSError:
                time.sleep(1)
        raise TimeoutError("Launcher took over five minutes")
    finally:
        if process.poll() is None:
            subprocess.run(['taskkill', '/T', '/F', '/PID', str(process.pid)], check=True)
            process.wait(timeout=15)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / 'FutureWork Finder'
        shutil.copytree(ROOT, folder, ignore=shutil.ignore_patterns('.git', '.venv', '__pycache__'))
        launch(folder, 8751)
        python = folder / '.venv' / 'Scripts' / 'python.exe'
        subprocess.run([python, '-c', f'import sys; print(sys.version); assert sys.version_info[:2] == {sys.version_info[:2]}'],
                       check=True)
        subprocess.run([python, '-m', 'pip', 'check'], cwd=folder, check=True)
        launch(folder, 8752)
        subprocess.run([python, '-m', 'pytest', '-q'], cwd=folder, check=True)
