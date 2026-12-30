"""Render the real offline canvas and its final transition using Chromium, Pillow and FFmpeg."""
import base64
import io
import os
from pathlib import Path
import subprocess
import tempfile

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent / "docs"
FPS = 25
SIZE = (1280, 720)


def render(directory):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        page = browser.new_page(viewport=dict(zip(["width", "height"], SIZE)))
        page.goto((ROOT / "studio.html").as_uri() + "#lab")
        page.wait_for_function("typeof scene!=='undefined' && !!output")
        page.evaluate("document.fonts.ready.then(()=>true)")
        page.wait_for_timeout(400)
        lab = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
        page.evaluate("""() => {
          const canvas = document.createElement('canvas');
          canvas.width=1280;canvas.height=720;
          window.renderFrame = t => {
            drawFilm(canvas.getContext('2d'),1280,720,t,scene);
            return [canvas.toDataURL('image/png').split(',')[1],ease((t-14.72)/.68)];
          };
        }""")
        length = page.evaluate("filmLength")
        for i in range(round(FPS * (length + 2))):
            t = i / FPS
            dest = directory / f"{i:04}.png"
            if t >= length:
                lab.save(dest, compress_level=1)
                continue
            encoded, mix = page.evaluate("t=>renderFrame(t)", t)
            pixels = base64.b64decode(encoded)
            if mix:
                source = Image.open(io.BytesIO(pixels)).convert("RGB")
                Image.blend(source, lab, mix).save(dest, compress_level=1)
            else:
                dest.write_bytes(pixels)
            if i == round(5.45 * FPS):
                (ROOT / "intro.png").write_bytes(pixels)
        browser.close()


def encode(directory):
    pattern = str(directory / "%04d.png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", pattern,
                    "-c:v", "libx264", "-threads", "4", "-pix_fmt", "yuv420p", "-crf", "17",
                    "-movflags", "+faststart", str(ROOT / "intro.mp4")], check=True)
    frames = []
    for frame in sorted(directory.glob("*.png"))[::2]:
        with Image.open(frame) as original:
            frames.append(original.convert("RGB").resize((896, 504), Image.Resampling.LANCZOS))
    frames[0].save(ROOT / "intro.webp", save_all=True, append_images=frames[1:], loop=0,
                   duration=80, quality=80, method=3)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        render(Path(tmp))
        encode(Path(tmp))
