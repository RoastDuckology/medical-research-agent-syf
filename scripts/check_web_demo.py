"""Browser acceptance checks against a running local synthetic workbench."""

from pathlib import Path
import argparse

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8767")
    parser.add_argument("--channel", default=None, help="Use installed chrome or msedge instead of bundled Chromium.")
    args = parser.parse_args()
    output = Path("data/runs/workbench-browser")
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel)
        for name, width, height in [("desktop", 1440, 1050), ("mobile", 390, 844), ("narrow", 320, 760)]:
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(args.url)
            page.wait_for_selector(".claim")
            assert page.locator(".claim").count() == 2
            page.locator('[data-citation="S02"]').click()
            assert "10.2" in page.locator("#source-detail mark").inner_text()
            assert page.locator("#metric-chart").evaluate(
                "c => {const a=c.getContext('2d').getImageData(0,0,c.width,c.height).data;"
                "let n=0;for(let i=3;i<a.length;i+=4)if(a[i])n++;return n>1000;}")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), name
            page.screenshot(path=str(output / f"{name}.png"), full_page=True)
            page.locator("#trace-tab").click()
            assert page.locator("#trace-list li").count() == 3
            page.locator("#report-tab").click()
            with page.expect_download() as download:
                page.locator("#download").click()
            assert download.value.suggested_filename.endswith(".md")
            page.locator('[data-view="library"]').click()
            page.locator("#library-search").fill("遮挡")
            assert page.locator(".library-row").count() >= 1
            page.locator(".library-row summary").first.click()
            assert page.locator(".library-content").first.is_visible()
            page.locator('[data-view="history"]').click()
            assert page.locator(".history-row").count() == 1
            page.locator(".history-row").click()
            page.locator("#query").fill("unrelatedastronomyquestion")
            page.locator("#submit").click()
            page.wait_for_selector(".no-match")
            assert page.locator("#source-count").inner_text() == "0"
            page.locator('[data-view="history"]').click()
            assert page.locator(".history-row").count() == 2
            page.locator("#clear-history").click()
            assert page.locator(".history-row").count() == 0
            assert not errors, errors
            print(f"PASS {name}: retrieval, citations, canvas pixels, trace, download, library, history, refusal, layout")
            page.close()
        browser.close()
    print(f"Screenshots: {output}")


if __name__ == "__main__":
    main()
