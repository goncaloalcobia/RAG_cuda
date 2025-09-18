# scrape_cuda_concepts_structured_v2.py
# pip install requests beautifulsoup4 lxml

import os, re, json, time
from typing import List, Dict, Optional
import requests
from bs4 import BeautifulSoup

UA = {"User-Agent": "CUDA-RAG/concepts-3.0"}
SLEEP = 0.1

LINKS = [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/driver-vs-runtime-api.html#driver-vs-runtime-api",
    "https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html#api-sync-behavior",
    "https://docs.nvidia.com/cuda/cuda-runtime-api/stream-sync-behavior.html#stream-sync-behavior",
    "https://docs.nvidia.com/cuda/cuda-runtime-api/graphs-thread-safety.html#graphs-thread-safety",
]

def fetch(url: str) -> BeautifulSoup:
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    return BeautifulSoup(r.content.decode("utf-8", "replace"), "lxml")

def clean(txt: Optional[str]) -> str:
    if not txt:
        return ""
    txt = txt.replace("\xa0", " ").replace("Â", " ")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt

def para_join(chunks: List[str]) -> str:
    chunks = [c for c in (clean(x) for x in chunks) if c]
    return "\n ".join(chunks)

def extract_main_title(soup: BeautifulSoup) -> str:
    h2 = soup.select_one("h2.topictitle2") or soup.find("h1") or soup.find("h2")
    return clean(h2.get_text(" ", strip=True)) if h2 else ""

def extract_description_and_subsections(soup: BeautifulSoup):
    """
    Pega em todos os <div class="section">.
    O primeiro pode ser a descrição inicial, os restantes são subseções.
    """
    sections = soup.select("article div.section")
    description = ""
    subsections = []

    for idx, sec in enumerate(sections):
        # título da subseção, se existir
        h = sec.find(["h2", "h3", "h4"])
        title = clean(h.get_text(" ", strip=True)) if h else ""

        # texto dentro da subseção
        parts = []
        for el in sec.select("p, li"):
            t = clean(el.get_text(" ", strip=True))
            if t:
                parts.append(t)
        text = para_join(parts)

        if idx == 0 and (not title or "default" not in title.lower()):
            # primeira secção -> descrição principal
            description = text
        else:
            subsections.append({"sub_title": title, "description": text})

    return description, subsections

def scrape_one(url: str) -> dict:
    soup = fetch(url)
    main_title = extract_main_title(soup)
    description, subsections = extract_description_and_subsections(soup)
    return {
        "url": url,
        "main_title": main_title,
        "description": description,
        "subsections": subsections,
    }

def main():
    os.makedirs("../data", exist_ok=True)
    out_path = "../data/cuda_concepts.jsonl"

    total = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for i, url in enumerate(LINKS, 1):
            try:
                rec = scrape_one(url)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total += 1
                print(f"[{i}/{len(LINKS)}] {url} -> OK ({len(rec['subsections'])} subseções)")
            except Exception as e:
                print(f"[ERRO] {url}: {e}")
            time.sleep(SLEEP)

    print(f"Concluído. {total} registos gravados em {out_path}")

if __name__ == "__main__":
    main()
