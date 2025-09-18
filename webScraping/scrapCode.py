# scrape_cuda_programming_guide_examples.py
# pip install requests beautifulsoup4 lxml

import os, re, json, time, hashlib
from typing import List, Optional
from urllib.parse import urljoin, urlsplit, urlunsplit
import requests
from bs4 import BeautifulSoup, Tag

BASE = "https://docs.nvidia.com/cuda/cuda-c-programming-guide/"
START = urljoin(BASE, "#")
UA = {"User-Agent": "CUDA-RAG/guide-examples-1.0"}
SLEEP = 0.12

# -------------- util --------------

def fetch(url: str) -> BeautifulSoup:
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    return BeautifulSoup(r.content.decode("utf-8", "replace"), "lxml")

def clean(txt: Optional[str]) -> str:
    if not txt:
        return ""
    txt = txt.replace("\xa0", " ").replace("\r", "")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt

def para_join(chunks: List[str]) -> str:
    chunks = [c for c in (clean(x) for x in chunks) if c]
    return "\n ".join(chunks)

def page_title(soup: BeautifulSoup) -> str:
    h = soup.find("h1") or soup.select_one("h2.topictitle2") or soup.find("h2") or soup.title
    return clean(h.get_text(" ", strip=True)) if h else ""

def with_anchor(base_url: str, anchor: Optional[str]) -> str:
    if not anchor:
        return base_url
    parts = list(urlsplit(base_url))
    parts[3] = ""  # strip query
    parts[4] = anchor
    return urlunsplit(parts)

def hash_code(txt: str) -> str:
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()

# -------------- descoberta de links --------------

def discover_links(url: str, soup: BeautifulSoup) -> List[str]:
    out = []
    for a in soup.select("a[href]"):
        href = a["href"].strip()
        if not href or href.startswith("mailto:") or href.startswith("#"):
            continue
        abs_url = urljoin(url, href)
        # limitar ao guia
        if not abs_url.startswith(BASE):
            continue
        if abs_url.lower().endswith(".pdf"):
            continue
        out.append(abs_url)
    # dedupe preservando ordem
    seen, final = set(), []
    for u in out:
        if u not in seen:
            seen.add(u)
            final.append(u)
    return final

# -------------- extração de contexto --------------

def nearest_section(node: Tag) -> Tag:
    # o guia usa <section id="..."> ou <div class="section" id="...">
    sec = node.find_parent(["section", "div"], class_=lambda c: c and "section" in c if isinstance(c, str) else True)
    return sec or node.parent

def section_title(sec: Tag) -> str:
    for lvl in ["h2", "h3", "h4", "h5"]:
        h = sec.find(lvl)
        if h:
            return clean(h.get_text(" ", strip=True))
    return ""

def sibling_paragraphs_around(node: Tag, max_before=3, max_after=2) -> List[str]:
    """
    Recolhe alguns parágrafos imediatamente antes/depois do bloco de código,
    limitados ao contêiner de secção.
    """
    sec = nearest_section(node)
    # caminhar irmãos anteriores no mesmo contêiner
    paras_before = []
    cur = node
    while cur and len(paras_before) < max_before:
        cur = cur.find_previous_sibling()
        if not cur:
            break
        if cur.name in ("h2", "h3", "h4", "h5"):
            break
        if cur.find("pre"):  # parou noutro código
            break
        # aceitar <p> e itens de lista
        parts = []
        for el in cur.select("p, li") if cur.name not in ("p", "li") else [cur]:
            t = clean(el.get_text(" ", strip=True))
            if t:
                parts.append(t)
        if not parts and cur.name in ("p", "li"):
            t = clean(cur.get_text(" ", strip=True))
            if t:
                parts.append(t)
        if parts:
            paras_before.insert(0, " ".join(parts))  # ordem natural
        # não atravessar fora da secção
        if cur == sec:
            break

    # irmãos seguintes
    paras_after = []
    cur = node
    while cur and len(paras_after) < max_after:
        cur = cur.find_next_sibling()
        if not cur:
            break
        if cur.name in ("h2", "h3", "h4", "h5"):
            break
        if cur.find("pre"):
            break
        parts = []
        for el in cur.select("p, li") if cur.name not in ("p", "li") else [cur]:
            t = clean(el.get_text(" ", strip=True))
            if t:
                parts.append(t)
        if not parts and cur.name in ("p", "li"):
            t = clean(cur.get_text(" ", strip=True))
            if t:
                parts.append(t)
        if parts:
            paras_after.append(" ".join(parts))
        if cur == sec:
            break

    return paras_before + paras_after

# -------------- extração de código --------------

def normalize_code_text(txt: str) -> str:
    # remover numeração e espaços estranhos
    txt = txt.replace("\xa0", " ").replace("\r", "")
    # alguns trechos vêm com linhas vazias múltiplas
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()

def collect_code_blocks(soup: BeautifulSoup) -> List[Tag]:
    """
    O guia usa: <div class="highlight c++ notranslate"><pre id="codecell...">...</pre>
    e variantes (c, cuda). Também há <pre class="literal-block"> em alguns sítios.
    """
    blocks = []
    # blocos highlight normais
    for pre in soup.select("div.highlight pre"):
        blocks.append(pre)
    # literal-block (Sphinx)
    for pre in soup.select("pre.literal-block"):
        if pre not in blocks:
            blocks.append(pre)
    return blocks

def extract_examples(url: str, soup: BeautifulSoup) -> List[dict]:
    results = []
    title_page = page_title(soup)
    seen_hashes = set()

    for pre in collect_code_blocks(soup):
        code = normalize_code_text(pre.get_text("\n", strip=False))
        if not code or len(code.splitlines()) < 2:
            continue

        code_hash = hash_code(code)
        if code_hash in seen_hashes:
            continue
        seen_hashes.add(code_hash)

        sec = nearest_section(pre)
        sec_title = section_title(sec) or title_page

        context_parts = []
        # parágrafos imediatamente à volta
        context_parts += sibling_paragraphs_around(pre, max_before=3, max_after=2)
        # se ainda ficou vazio, tenta o primeiro parágrafo da secção
        if not context_parts and sec:
            first_p = sec.find("p")
            if first_p:
                t = clean(first_p.get_text(" ", strip=True))
                if t:
                    context_parts.append(t)

        context = para_join(context_parts)

        # âncora (se houver id de secção)
        anchor = None
        if sec and sec.has_attr("id"):
            anchor = sec["id"]
        elif pre.has_attr("id"):
            anchor = pre["id"]

        results.append({
            "url": with_anchor(url.split("#")[0], anchor),
            "title": sec_title or title_page,
            "context": context,
            "code": code,
        })
    return results

# -------------- main --------------

def main():
    os.makedirs("../data", exist_ok=True)
    out_path = "../data/cuda_examples.jsonl"

    queue = [START]
    visited = set()
    total = 0

    with open(out_path, "w", encoding="utf-8") as f:
        while queue:
            url = queue.pop(0)
            if url in visited:
                continue
            visited.add(url)
            try:
                soup = fetch(url)
                examples = extract_examples(url, soup)
                for ex in examples:
                    # garantir separador de parágrafos no contexto
                    if ex["context"]:
                        ex["context"] = para_join(ex["context"].split("\n ")) if "\n " in ex["context"] else ex["context"]
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    total += 1
                # seguir ligações internas do guia
                for child in discover_links(url, soup):
                    if child not in visited and child not in queue:
                        queue.append(child)
                print(f"[OK] {url} -> {len(examples)} exemplos (acum: {total})")
            except Exception as e:
                print(f"[ERRO] {url}: {e}")
            time.sleep(SLEEP)

    print(f"Concluído. {total} exemplos gravados em {out_path}")

if __name__ == "__main__":
    main()
