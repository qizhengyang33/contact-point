"""Pictures of the web page's example for the demo video and the README.

Usage:
    python app.py                    # in another terminal
    python scripts/capture_page.py

Drives a headless Firefox with a temporary profile of its own (Marionette, the remote control
built into Firefox), so nothing has to be installed and the normal Firefox is not touched. Writes
whole-page screenshots at double resolution and the place of the clicked button to
output/demo/page/. Only the example is opened, no video is uploaded.
"""

import argparse
import base64
import json
import socket
import subprocess
import tempfile
import time
from pathlib import Path

FIREFOX = "/Applications/Firefox.app/Contents/MacOS/firefox"
OUT = Path("output/demo/page")
PORT = 2838
PREFERENCES = {
    "marionette.port": PORT,
    "layout.css.prefers-color-scheme.content-override": 1,  # light
    "layout.css.devPixelsPerPx": "2.0",
    "datareporting.policy.dataSubmissionEnabled": False,
}
EXAMPLE, FOREHANDS, EARLIER = "See an example first", "See the single forehands", "‹ Earlier frame"
BUTTON = (
    "[...document.querySelectorAll('button')].find(b => b.offsetParent && b.innerText.trim() == "
)


class Firefox:
    """The few Marionette commands needed here: ``<length>:<json>`` messages over a socket."""

    def __init__(self) -> None:
        for _ in range(80):
            try:
                self.socket = socket.create_connection(("127.0.0.1", PORT), timeout=30)
                break
            except OSError:
                time.sleep(0.25)
        else:
            raise RuntimeError("Firefox did not start")
        self.count = 0
        self._read()  # greeting
        self.command("WebDriver:NewSession")

    def _read(self) -> list:
        size = b""
        while not size.endswith(b":"):
            size += self.socket.recv(1)
        data = b""
        while len(data) < int(size[:-1]):
            data += self.socket.recv(int(size[:-1]) - len(data))
        return json.loads(data)

    def command(self, name: str, **parameters: object) -> dict:
        self.count += 1
        message = json.dumps([0, self.count, name, parameters]).encode()
        self.socket.sendall(str(len(message)).encode() + b":" + message)
        _, _, error, result = self._read()
        if error:
            raise RuntimeError(error["message"])
        return result

    def script(self, code: str) -> object:
        return self.command("WebDriver:ExecuteScript", script=code, args=[])["value"]

    def wait_for(self, condition: str, limit_s: float = 25) -> None:
        end = time.time() + limit_s
        while not self.script(f"return Boolean({condition})"):
            if time.time() > end:
                raise TimeoutError(condition)
            time.sleep(0.1)

    def click(self, label: str) -> None:
        self.script(f"{BUTTON}{json.dumps(label)}).click()")

    def picture(self, name: str) -> None:
        """The whole page, also the part below the window."""
        data = self.command("WebDriver:TakeScreenshot", full=True, hash=False)["value"]
        (OUT / f"{name}.png").write_bytes(base64.b64decode(data))


def capture(firefox: Firefox, url: str) -> None:
    firefox.command("WebDriver:SetWindowRect", width=1000, height=700)
    firefox.command("WebDriver:Navigate", url=url)
    firefox.wait_for(f"{BUTTON}{json.dumps(EXAMPLE)})")
    time.sleep(1)  # fonts and layout
    box = firefox.script(
        f"const r = {BUTTON}{json.dumps(EXAMPLE)}).getBoundingClientRect();"
        "return [2 * (r.x + r.width / 2), 2 * (r.y + scrollY + r.height / 2)];"
    )
    (OUT / "click.json").write_text(json.dumps(box))
    firefox.picture("start")

    firefox.click(EXAMPLE)
    firefox.wait_for("document.querySelector('.verdict')")
    time.sleep(4)  # the note of the LLM replaces the rule sentence
    firefox.picture("result")

    firefox.click(FOREHANDS)
    firefox.wait_for("(document.querySelector('.timeline') || {}).offsetParent")
    time.sleep(1.5)  # the picture is drawn when the step opens
    firefox.picture("forehand0")
    for step in (1, 2):
        firefox.click(EARLIER)
        time.sleep(1)
        firefox.picture(f"forehand{step}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:7860/?__theme=light")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        lines = [f"user_pref({json.dumps(k)}, {json.dumps(v)});" for k, v in PREFERENCES.items()]
        Path(profile, "user.js").write_text("\n".join(lines))
        browser = subprocess.Popen(
            [FIREFOX, "--headless", "--no-remote", "--marionette", "--profile", profile],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )  # fmt: skip
        try:
            capture(Firefox(), args.url)
        finally:
            browser.terminate()
            browser.wait(timeout=10)
    print("\n".join(str(path) for path in sorted(OUT.iterdir())))


if __name__ == "__main__":
    main()
