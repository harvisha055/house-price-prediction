"""Capture full-resolution screenshots of every page of the running app (headless Edge/Chrome).

Usage (app must be running at http://localhost:8501, API optional at :8000):
    python tools/take_screenshots.py screenshots
Requires:  python -m pip install playwright   (uses the installed Edge/Chrome; no browser download)
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "screenshots")
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://localhost:8501"


def settle(page, extra=1200):
    page.wait_for_timeout(500)
    page.wait_for_function(
        "() => { const w = document.querySelector('[data-testid=\"stStatusWidget\"]');"
        " return !w || !w.innerText.includes('Running'); }", timeout=120000)
    page.wait_for_function(  # no loading placeholders left
        "() => !document.querySelector('[data-testid=\"stSkeleton\"]')", timeout=120000)
    page.wait_for_function(  # plotly charts drawn
        "() => [...document.querySelectorAll('.js-plotly-plot')].every(p => p.querySelector('.main-svg'))",
        timeout=60000)
    page.wait_for_function(  # data grids drawn
        "() => [...document.querySelectorAll('[data-testid=\"stDataFrame\"]')].filter(d => d.offsetParent !== null && !d.closest('details:not([open])')).every(d => d.querySelector('canvas'))",
        timeout=60000)
    page.wait_for_timeout(extra + 1500)


def open_page(page, path, height):
    page.set_viewport_size({"width": 1500, "height": height})
    page.goto(f"{URL}/{path}")
    page.locator('[data-testid="stMainBlockContainer"], .block-container').first.wait_for(timeout=120000)
    page.wait_for_timeout(1500)
    settle(page, 2000)


def shot(page, name):
    page.screenshot(path=OUT / name)
    print("saved", name)


with sync_playwright() as p:
    try:
        browser = p.chromium.launch(channel="msedge", headless=True)
    except Exception:
        browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1500, "height": 1000}, color_scheme="light", device_scale_factor=1.25)

    open_page(page, "", 1320)
    settle(page, 4000)
    shot(page, "01_dashboard.png")

    open_page(page, "predict", 1350)
    shot(page, "02_valuation_family_home.png")

    page.get_by_text("Starter flat", exact=True).first.click()
    settle(page)
    asking = page.get_by_label("Asking price (₹ lakh)", exact=True).and_(page.locator("input"))
    asking.fill("75")
    asking.press("Enter")
    settle(page)
    page.get_by_role("tab", name="Value boosters").click()
    settle(page)
    shot(page, "03_valuation_deal_and_boosters.png")

    open_page(page, "scenarios", 1300)
    slider = page.locator('[data-testid="stSlider"]').first.locator('[role="slider"], input[type="range"]').first
    slider.focus()
    for _ in range(30):
        slider.press("ArrowRight")
    settle(page)
    shot(page, "04_scenario_studio.png")

    open_page(page, "properties", 1050)
    shot(page, "05_property_records.png")

    open_page(page, "batch", 1300)
    shot(page, "06_batch_upload.png")

    open_page(page, "analytics", 1500)
    shot(page, "07_market_analytics.png")

    open_page(page, "model", 1050)
    shot(page, "08_model_comparison.png")
    page.get_by_role("tab", name="Diagnostics").click()
    settle(page)
    page.set_viewport_size({"width": 1500, "height": 1200})
    settle(page)
    shot(page, "09_model_diagnostics.png")

    open_page(page, "api_docs", 1050)
    page.get_by_role("button", name="Send request").click()
    settle(page)
    shot(page, "10_rest_api.png")

    open_page(page, "about", 1150)
    shot(page, "11_about.png")

    browser.close()
print("done")
