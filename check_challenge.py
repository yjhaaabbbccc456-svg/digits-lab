"""Optional end-to-end check. Requires Playwright and Chromium. No saved user profile."""
import csv
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent


def write_digit(page, points):
    page.locator("#board").scroll_into_view_if_needed()
    rect = page.locator("#board").bounding_box()
    for i, (x, y) in enumerate(points):
        page.mouse.move(rect["x"] + x * rect["width"], rect["y"] + y * rect["height"], steps=5)
        if not i:
            page.mouse.down()
    page.mouse.up()


def check(page):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("request", lambda req: errors.append(req.url) if req.url.startswith("http") else None)
    page.set_default_timeout(6000)
    page.goto((ROOT / "docs/studio.html").as_uri() + "#lab")
    find = page.locator
    click = lambda name: find("#" + name).click()
    digit = lambda n: find("#labels button").nth(n).click()
    click("battle")
    assert find("#review").is_disabled()
    seven = [(.19, .16), (.78, .16), (.50, .57), (.35, .89)]
    write_digit(page, seven)
    digit(7)
    click("review")
    assert "0 / 64" in find("#delta").inner_text()
    click("close")
    click("again")
    write_digit(page, seven)
    find("#panels button").nth(3).click()
    find("#angle").fill("42")
    find("#noise").fill("3")
    digit(7)
    click("review")
    assert not find("#delta").inner_text().startswith("0 / 64")
    assert find(".reviewTable tbody tr").count() == 4
    assert find("#refPick option:disabled").count() == 1
    click("trace")
    find("#refPick").select_option("0")
    assert "两轮标签相同" in find("#delta").inner_text()
    find("#roundPick").select_option("0")
    assert find("#refPick").input_value() == "-1"
    click("close")
    click("again")
    write_digit(page, [(.36, .3), (.53, .15), (.53, .88)])
    digit(1)
    click("review")
    find("#refPick").select_option("0")
    assert "标签不同" in find("#delta").inner_text()
    with page.expect_download() as dl:
        click("saveRounds")
    with dl.value.path().open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    for index, row in enumerate(rows):
        assert row["model"] == ("knn", "svm", "forest", "mlp")[index % 4]
        assert int(row["round"]) == index // 4 + 1
        assert int(row["label"]) == (7, 7, 1)[index // 4]
        assert int(row["correct"]) == (row["prediction"] == row["label"])
        assert int(row["changed"]) == (row["prediction"] != row["original_prediction"])
        assert abs(sum(float(row[f"p{k}"]) for k in range(10)) - 1) < 1e-10
        assert all(0 <= int(row[f"pixel{k}"]) <= 16 for k in range(64))
    assert rows[4]["angle"] == "42" and rows[4]["noise"] == "3"
    assert rows[0]["noise"] == rows[8]["noise"] == "0"
    for width in [1280, 768, 390, 320]:
        page.set_viewport_size(dict(width=width, height=800))
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        assert find("#modal").evaluate("e => e.scrollWidth <= e.clientWidth")
    click("trace")
    click("close")
    click("restart")
    assert find("#review").is_disabled()
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        check(browser.new_page(viewport={"width": 1280, "height": 720}))
        browser.close()
    print("Challenge replay, comparison and export passed")
