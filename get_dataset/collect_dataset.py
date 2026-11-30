import hashlib
import html
import re
import time
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None

TASKS = {
    "trimmer_resistor": [
        "RM065 trimmer potentiometer",
        "3362P trimmer resistor pcb",
        "trimmer potentiometer circuit board",
        "trimpot resistor macro photo",
    ],
    "pot_3296w": [
        "3296W potentiometer",
        "Bourns 3296W pcb",
        "3296W multiturn trimmer",
        "3296W trimpot breadboard",
    ],
    "background_pcb": [
        "printed circuit board electronic components close up",
    ],
}

BASE_DIR = Path("raw_dataset")
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def fetch_bing_urls(query: str, limit: int = 40) -> list[str]:
    urls = []
    for offset in (0, 35):
        if len(urls) >= limit:
            break
        try:
            resp = requests.get(
                "https://www.bing.com/images/async",
                params={"q": query, "first": offset, "count": 35, "mmasync": 1},
                headers=HEADERS,
                timeout=12,
            )
            text = html.unescape(resp.text)
            found = re.findall(r'"murl":"(https?://[^"]+)"', text)
            urls.extend(found)
        except Exception as e:
            print(f"  [Bing error] {e}")
        time.sleep(0.5)
    return list(dict.fromkeys(urls))[:limit]


def fetch_ddg_urls(query: str, limit: int = 30) -> list[str]:
    if DDGS is None:
        return []
    try:
        with DDGS() as ddgs:
            results = ddgs.images(query, max_results=limit)
            return [r["image"] for r in results if r.get("image")]
    except Exception as e:
        print(f"  [DDG error] {e}")
        return []


def download_and_validate(urls: list[str], out_dir: Path, seen_hashes: set[str], max_save: int = 35) -> int:
    saved = 0
    existing = len(list(out_dir.glob("*.jpg")))

    for url in urls:
        if saved >= max_save:
            break
        try:
            r = requests.get(url, headers=HEADERS, timeout=8)
            if r.status_code != 200 or len(r.content) < 5000:
                continue

            img = Image.open(BytesIO(r.content))
            w, h = img.size
            if min(w, h) < 150:  # відкидаємо дрібні прев'ю та іконки
                continue

            img = img.convert("RGB")
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=92)
            jpg_bytes = buf.getvalue()

            digest = hashlib.md5(jpg_bytes).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)

            existing += 1
            (out_dir / f"{out_dir.name}_{existing:04d}.jpg").write_bytes(jpg_bytes)
            saved += 1
        except Exception:
            continue

    return saved


def main():
    seen_hashes = set()
    for cls_name, queries in TASKS.items():
        out_dir = BASE_DIR / cls_name
        out_dir.mkdir(parents=True, exist_ok=True)
        total_cls = 0

        for q in queries:
            print(f"\n[{cls_name}] Запит: {q}")
            urls = fetch_bing_urls(q, limit=40)
            if len(urls) < 15:
                urls.extend(fetch_ddg_urls(q, limit=30))
            urls = list(dict.fromkeys(urls))
            print(f"  Знайдено URL: {len(urls)}")

            count = download_and_validate(urls, out_dir, seen_hashes, max_save=30)
            total_cls += count
            print(f"  Збережено валідних JPG: {count}")

        print(f"==> Разом у '{cls_name}': {len(list(out_dir.glob('*.jpg')))} файлів")


if __name__ == "__main__":
    main()