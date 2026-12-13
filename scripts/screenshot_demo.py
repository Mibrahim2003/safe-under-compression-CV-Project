"""Take an offline screenshot of the running local demo (Playwright, headless Chromium).

Usage: python scripts/screenshot_demo.py <image path> <out.png> [port]
The demo must already be running on 127.0.0.1:<port>. The image is uploaded through the
page's own file input; nothing leaves the machine.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(__file__).resolve().parents[1] / ".cache" / "ms-playwright"))
from playwright.sync_api import sync_playwright


def main(img, out, port="8501", hh="no"):
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1400, "height": 1800}, device_scale_factor=1)
        page.goto(f"http://127.0.0.1:{port}", wait_until="networkidle")
        page.wait_for_selector("text=SAFE under compression", timeout=60000)
        page.set_input_files("input[type=file]", img)
        page.wait_for_selector("text=Exact crop the detector sees", timeout=120000)
        page.get_by_role("button", name="Compare Original, Q95, Q75 and Q50").click()
        page.wait_for_selector("text=/Threshold crossing|No decision changes/", timeout=120000)
        if hh == "hh":
            page.get_by_text("Teaching view: the HH wavelet detail map").click()
            page.wait_for_timeout(2500)
        page.wait_for_timeout(1500)
        page.screenshot(path=out, full_page=True)
        b.close()
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
