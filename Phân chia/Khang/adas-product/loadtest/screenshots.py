"""PNG screenshots of Swagger (/docs) and, when Grafana allows anonymous viewing, of dashboard adas-overview.

  python loadtest/screenshots.py [--from-utc 2026-11-12T08:00:00Z --to-utc ...] [--out results/screenshots]

Uses an installed Chrome/Edge (Playwright channel), so no browser download. Never logs in: if Grafana redirects to its
login page the dashboard shot is skipped and the reason is printed (the compose does not provision anonymous access).
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from playwright.sync_api import sync_playwright

DEFAULT_GATEWAY = "http://localhost:8000"
DEFAULT_GRAFANA = "http://localhost:3000"
DASH_PATH = "/d/adas-overview"      # dashboard uid from configs/grafana/dashboards/adas-overview.json
VIEWPORT = {"width": 1600, "height": 1000}
CHANNELS = ("chrome", "msedge")     # B1: whichever is installed
SETTLE_MS = 4000


def _ms(utc: str) -> int:
    return int(datetime.fromisoformat(utc.replace("Z", "+00:00")).timestamp() * 1000)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", default=os.environ.get("GATEWAY_URL", DEFAULT_GATEWAY))
    ap.add_argument("--grafana", default=os.environ.get("GRAFANA_URL", DEFAULT_GRAFANA))
    ap.add_argument("--from-utc")
    ap.add_argument("--to-utc")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "screenshots"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = None
        for ch in CHANNELS:
            try:
                browser = p.chromium.launch(channel=ch, headless=True)
                print(f"browser: {ch}")
                break
            except Exception as e:  # noqa: BLE001
                print(f"channel {ch} unavailable: {str(e).splitlines()[0]}")
        if browser is None:
            print("no Chrome/Edge available")
            return 1
        page = browser.new_page(viewport=VIEWPORT)
        page.goto(f"{a.gateway}/docs", wait_until="networkidle")
        page.wait_for_selector(".opblock", timeout=30000)
        page.screenshot(path=str(out / "swagger_docs.png"), full_page=True)
        print(f"wrote {out / 'swagger_docs.png'}")

        q = ""
        if a.from_utc and a.to_utc:
            q = f"?from={_ms(a.from_utc)}&to={_ms(a.to_utc)}&kiosk"
        page.goto(f"{a.grafana}{DASH_PATH}{q}", wait_until="networkidle")
        page.wait_for_timeout(SETTLE_MS)
        if "/login" in page.url:
            print("grafana: anonymous viewing is not provisioned (redirected to /login); dashboard shot skipped")
        else:
            page.screenshot(path=str(out / "grafana_adas_overview.png"), full_page=True)
            print(f"wrote {out / 'grafana_adas_overview.png'}")
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
