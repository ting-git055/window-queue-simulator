"""Capture README screenshots and a 10-second demo GIF for the queue app.

Start the Streamlit app first, then run in a second terminal:

    streamlit run app.py
    python scripts/capture_assets.py

Requires Selenium 4 and an installed Edge (default) or Chrome browser.  Selenium
Manager resolves the matching browser driver on first use.
"""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

from PIL import Image
from selenium import webdriver
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.support.ui import WebDriverWait

VIEWPORT_WIDTH = 1440
OVERVIEW_HEIGHT = 1320
SCREEN_HEIGHT = 1100
COMPARISON_HEIGHT = 1360
GIF_WIDTH = 1100

SCREENSHOTS = {
    "overview": "app-overview.png",
    "comparison": "app-comparison.png",
    "process": "app-process.png",
}

# (kind, action, duration_ms); action is "top", "comparison", "process" for
# scroll positions or a tuple ("target", ArrowRight) / ("windows", ArrowLeft).
GIF_FRAMES: tuple[tuple[str, object, int], ...] = (
    ("top", "top", 1300),
    ("comparison", "comparison", 1300),
    ("comparison", ("target", Keys.ARROW_RIGHT), 1500),
    ("comparison", ("windows", Keys.ARROW_LEFT), 1300),
    ("process", "process", 1500),
    ("process", ("windows", Keys.ARROW_LEFT), 1500),
    ("top", "top", 1600),
)


def _make_driver(url: str, browser: str) -> webdriver.Remote:
    options = ChromeOptions() if browser == "chrome" else EdgeOptions()
    for argument in (
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=1",
        "--no-first-run",
    ):
        options.add_argument(argument)
    driver = webdriver.Chrome(options=options) if browser == "chrome" else webdriver.Edge(options=options)
    driver.set_page_load_timeout(60)
    driver.get(url)
    return driver


def _set_viewport(driver: webdriver.Remote, width: int, height: int) -> None:
    driver.execute_cdp_cmd(
        "Emulation.setDeviceMetricsOverride",
        {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False},
    )


def _wait_ready(driver: webdriver.Remote, timeout: float = 120.0) -> None:
    WebDriverWait(driver, timeout).until(
        lambda current: "窗口排队模拟器" in current.find_element(By.TAG_NAME, "body").text
        and current.execute_script(
            "return document.querySelectorAll('[data-testid=\"stDataFrame\"]').length"
        )
        >= 1
    )
    WebDriverWait(driver, timeout).until(
        lambda current: current.execute_script(
            "return document.querySelectorAll('[data-testid=\"stException\"]').length"
        )
        == 0
    )
    time.sleep(2.0)


def _scroll_to(driver: webdriver.Remote, y: int) -> None:
    driver.execute_script(
        """
        const main = document.querySelector('[data-testid="stMain"]');
        if (main) main.scrollTo(0, arguments[0]);
        """,
        int(y),
    )
    time.sleep(1.0)


def _heading_document_y(driver: webdriver.Remote, heading: str) -> float | None:
    return driver.execute_script(
        """
        const main = document.querySelector('[data-testid="stMain"]');
        if (!main) return null;
        const target = [...main.querySelectorAll('h2')]
          .find(element => element.textContent.includes(arguments[0]));
        if (!target) return null;
        return main.scrollTop + target.getBoundingClientRect().top;
        """,
        heading,
    )


def _wait_text(driver: webdriver.Remote, text: str, timeout: float = 90.0) -> None:
    WebDriverWait(driver, timeout).until(
        lambda current: text in current.find_element(By.TAG_NAME, "body").text
    )


def _thumb_text(driver: webdriver.Remote, slider_index: int) -> str:
    slider = driver.find_elements(By.CSS_SELECTOR, '[data-testid="stSlider"]')[slider_index]
    return slider.find_element(
        By.CSS_SELECTOR, '[data-testid="stSliderThumbValue"]'
    ).text.strip()


def _press_slider(driver: webdriver.Remote, slider_index: int, key: str) -> None:
    thumb_before = _thumb_text(driver, slider_index)
    sliders = driver.find_elements(By.CSS_SELECTOR, '[data-testid="stSlider"]')
    slider_input = sliders[slider_index].find_element(By.CSS_SELECTOR, 'input[type="range"]')
    driver.execute_script("arguments[0].focus();", slider_input)
    slider_input.send_keys(key)

    def thumb_changed(current: webdriver.Remote) -> bool:
        try:
            return _thumb_text(current, slider_index) != thumb_before
        except Exception:  # DOM can be briefly replaced during a rerun
            return False

    WebDriverWait(driver, 60).until(thumb_changed)
    time.sleep(0.6)


def _screenshot(driver: webdriver.Remote) -> bytes:
    return driver.get_screenshot_as_png()


def _capture_screenshots(driver: webdriver.Remote, images_dir: Path) -> None:
    _set_viewport(driver, VIEWPORT_WIDTH, OVERVIEW_HEIGHT)
    _wait_ready(driver)
    _scroll_to(driver, 0)
    time.sleep(1.0)
    (images_dir / SCREENSHOTS["overview"]).write_bytes(_screenshot(driver))

    _set_viewport(driver, VIEWPORT_WIDTH, COMPARISON_HEIGHT)
    time.sleep(0.8)

    comparison_y = _heading_document_y(driver, "窗口数对比与配置建议")
    if comparison_y is None:
        raise RuntimeError("找不到“窗口数对比与配置建议”标题。")
    _scroll_to(driver, max(0, int(comparison_y - 82)))
    time.sleep(1.2)
    (images_dir / SCREENSHOTS["comparison"]).write_bytes(_screenshot(driver))

    _set_viewport(driver, VIEWPORT_WIDTH, SCREEN_HEIGHT)
    time.sleep(0.8)
    process_y = _heading_document_y(driver, "排队过程")
    if process_y is None:
        raise RuntimeError("找不到“排队过程”标题。")
    _scroll_to(driver, max(0, int(process_y - 82)))
    time.sleep(1.2)
    (images_dir / SCREENSHOTS["process"]).write_bytes(_screenshot(driver))


def _capture_gif_frames(driver: webdriver.Remote) -> tuple[list[Image.Image], list[int]]:
    _set_viewport(driver, VIEWPORT_WIDTH, SCREEN_HEIGHT)
    _wait_ready(driver)
    _scroll_to(driver, 0)

    comparison_y = _heading_document_y(driver, "窗口数对比与配置建议") or 0
    process_y = _heading_document_y(driver, "排队过程") or 0
    scroll_positions = {
        "top": 0,
        "comparison": max(0, int(comparison_y - 82)),
        "process": max(0, int(process_y - 82)),
    }

    frames: list[Image.Image] = []
    durations: list[int] = []
    windows_presses = 0
    for scroll_name, action, duration in GIF_FRAMES:
        desired_scroll = scroll_positions[scroll_name]
        current_scroll = driver.execute_script(
            "return document.querySelector('[data-testid=\"stMain\"]').scrollTop;"
        )
        if int(current_scroll) != desired_scroll:
            _scroll_to(driver, desired_scroll)
            time.sleep(0.5)

        if isinstance(action, tuple):
            slider_name, key = action
            if slider_name == "target":
                _press_slider(driver, 1, key)
                _wait_text(driver, "建议至少开放 3 个窗口")
            elif slider_name == "windows":
                _press_slider(driver, 0, key)
                windows_presses += 1
                if windows_presses == 1:
                    _wait_text(driver, "当前选择 c = 3 · 与建议一致")
                else:
                    _wait_text(driver, "当前 c = 2 不稳定")
            time.sleep(0.8)

        frames.append(Image.open(io.BytesIO(_screenshot(driver))).convert("RGB"))
        durations.append(duration)

    return frames, durations


def _save_gif(frames: list[Image.Image], durations: list[int], path: Path) -> None:
    resized: list[Image.Image] = []
    for frame in frames:
        height = round(frame.height * GIF_WIDTH / frame.width)
        resized.append(frame.resize((GIF_WIDTH, height), Image.Resampling.LANCZOS))
    palette_frames = [
        frame.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        for frame in resized
    ]
    palette_frames[0].save(
        path,
        save_all=True,
        append_images=palette_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=2,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501", help="运行中的 Streamlit 地址")
    parser.add_argument(
        "--docs-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs"
    )
    parser.add_argument("--browser", choices=("edge", "chrome"), default="edge")
    args = parser.parse_args(argv)

    docs_dir: Path = args.docs_dir
    images_dir = docs_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    driver = _make_driver(args.url, args.browser)
    try:
        _capture_screenshots(driver, images_dir)
        frames, durations = _capture_gif_frames(driver)
    finally:
        driver.quit()

    gif_path = docs_dir / "demo.gif"
    _save_gif(frames, durations, gif_path)
    print(f"截图已写入：{images_dir}")
    print(f"演示动图已写入：{gif_path}（{sum(durations) / 1000:.1f} 秒，{len(frames)} 帧）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
