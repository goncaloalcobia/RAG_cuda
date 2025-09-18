# scrape_cuda_data_structures.py
# pip install requests beautifulsoup4 lxml

import os, re, json, time
from typing import List, Dict, Optional
from urllib.parse import urljoin, urlsplit, urlunsplit
import requests
from bs4 import BeautifulSoup, Tag

BASE = "https://docs.nvidia.com/cuda/cuda-runtime-api/"
INDEX = urljoin(BASE, "annotated.html#annotated")
UA = {"User-Agent": "CUDA-RAG/datastructs-1.1"}
SLEEP = 0.12


# ----------------- util -----------------

def fetch(url: str) -> BeautifulSoup:
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    return BeautifulSoup(r.content.decode("utf-8", "replace"), "lxml")

def clean(txt: Optional[str]) -> str:
    if not txt:
        return ""
    txt = txt.replace("\xa0", " ").replace("Â", " ")
    txt = re.sub(r"\s+", " ", txt).strip()
    txt = txt.replace("— -", "— ").replace("- -", "- ").replace(" ,", ",")
    return txt

def para_join(chunks: List[str]) -> str:
    chunks = [c for c in (clean(x) for x in chunks) if c]
    # quebra de parágrafo pedida
    return "\n ".join(chunks)

def with_anchor(base_url: str, anchor: Optional[str]) -> str:
    if not anchor:
        return base_url
    parts = list(urlsplit(base_url))
    parts[3] = ""  # remove query
    parts[4] = anchor  # set fragment
    return urlunsplit(parts)


# ----------------- navegação -----------------

def get_struct_links() -> List[str]:
    """Devolve todos os links das data structures a partir da página annotated.html"""
    soup = fetch(INDEX)
    links = []
    for a in soup.select("dl.table-display a[href]"):
        href = a.get("href")
        if not href or href.startswith("#"):
            continue
        abs_url = urljoin(BASE, href)
        links.append(abs_url)
    # dedupe preservando ordem
    seen, out = set(), []
    for u in links:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


# ----------------- parsing de cada struct -----------------

def get_title(soup: BeautifulSoup) -> str:
    h = soup.select_one("h2.topictitle2") or soup.find("h1") or soup.find("h2")
    return clean(h.get_text(" ", strip=True)) if h else "Unknown Struct"

def first_description_block(soup: BeautifulSoup) -> Optional[Tag]:
    """Apanha o bloco introdutório antes das secções de membros."""
    article = soup.find("article") or soup
    for sec in article.select("div.section"):
        # se já é um cabeçalho de membros, parámos
        if sec.find("h3", class_=re.compile(r"(fake_)?sectiontitle", re.I)):
            break
        if clean(sec.get_text()):
            return sec
    return None

def extract_description(soup: BeautifulSoup) -> str:
    sec = first_description_block(soup)
    if not sec:
        h2 = soup.select_one("h2.topictitle2")
        p = h2.find_next("p") if h2 else None
        return clean(p.get_text()) if p else ""
    parts = []
    for el in sec.select("p, li"):
        t = clean(el.get_text())
        if t:
            parts.append(t)
    if parts:
        return para_join(parts)
    return clean(sec.get_text())

HEADERS_ALIASES = tuple(s.lower() for s in (
    "Public Variables", "Public Members", "Public Attributes"
))

def _header_matches(h: Tag, expected: str) -> bool:
    return clean(h.get_text(" ", strip=True)).lower() == expected.lower()

def find_desc_dl_after_header(soup: BeautifulSoup, header_text: str) -> Optional[Tag]:
    """Procura o <dl class='description'> a seguir a um h3.* com texto header_text."""
    for h3 in soup.select("h3.fake_sectiontitle.member_header, h3.sectiontitle"):
        if _header_matches(h3, header_text):
            dl = h3.find_next("dl", class_="description")
            if dl:
                return dl
    return None

def find_members_dl_after_header(soup: BeautifulSoup, header_texts=HEADERS_ALIASES) -> Optional[Tag]:
    """Procura o <dl class='members'> a seguir a um cabeçalho 'Public *'."""
    for h3 in soup.select("h3.fake_sectiontitle.member_header, h3.sectiontitle"):
        if clean(h3.get_text(" ", strip=True)).lower() in header_texts:
            # apanhar o próximo <dl> que tenha class 'members'
            dl = h3.find_next("dl")
            while dl and "members" not in (dl.get("class") or []):
                dl = dl.find_next("dl")
            return dl
    return None

def parse_dt_dd_list(dl: Tag) -> List[Dict[str, str]]:
    """
    Converte um <dl class="description"> em lista de dicts:
      - declaration: linha do <dt>
      - text: descrição no <dd>
    """
    out: List[Dict[str, str]] = []
    if not dl:
        return out
    dts = dl.find_all("dt", class_="description")
    dds = dl.find_all("dd", class_="description")
    for dt, dd in zip(dts, dds):
        declaration = clean(dt.get_text(" ", strip=True))
        text = clean(dd.get_text(" ", strip=True))
        out.append({"declaration": declaration, "text": text})
    if not out:
        for dt in dl.find_all("dt"):
            dd = dt.find_next_sibling("dd")
            out.append({
                "declaration": clean(dt.get_text(" ", strip=True)),
                "text": clean(dd.get_text(" ", strip=True)) if dd else ""
            })
    return out

def parse_members_compact(dl_members: Tag) -> List[Dict[str, str]]:
    """
    Extrai as 'Public Variables' do <dl class="members">.
    Normalmente cada item é um <dt> (ou <dd>) com a assinatura do membro.
    Devolvemos uma lista de dicts: {"declaration": "..."}.
    """
    out: List[Dict[str, str]] = []
    if not dl_members:
        return out

    # Preferir só filhos diretos para evitar nested ruído.
    for el in dl_members.find_all(["dt", "dd"], recursive=False):
        t = clean(el.get_text(" ", strip=True))
        if t:
            out.append({"declaration": t})

    # Fallback: se não apanhou nada, percorre todos, inclusive recursivo.
    if not out:
        for el in dl_members.find_all(["dt", "dd"]):
            t = clean(el.get_text(" ", strip=True))
            if t:
                out.append({"declaration": t})

    # Dedupe mantendo ordem
    seen, deduped = set(), []
    for item in out:
        key = item["declaration"]
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped

def parse_struct_page(url: str) -> Dict:
    soup = fetch(url)
    title = get_title(soup)
    description = extract_description(soup)

    # Public Variables (em <dl class="members">)
    dl_pub_members = find_members_dl_after_header(soup, HEADERS_ALIASES)
    public_variables = parse_members_compact(dl_pub_members) if dl_pub_members else []

    # Variables (detalhadas em <dl class="description">)
    dl_vars = find_desc_dl_after_header(soup, "Variables")
    variables = parse_dt_dd_list(dl_vars) if dl_vars else []

    # Anchor opcional
    anchor = None
    a = soup.find("a", attrs={"name": re.compile(r"^(struct|class)")})
    if a and a.has_attr("name"):
        anchor = a["name"]

    return {
        "url": with_anchor(url.split("#")[0], anchor),
        "title": title,
        "description": description,
        "public_variables": public_variables,
        "variables": variables,
    }


# ----------------- run -----------------

def main():
    os.makedirs("../data", exist_ok=True)
    links = get_struct_links()
    print(f"Estruturas encontradas: {len(links)}")

    out_path = "../data/cuda_datafields.jsonl"
    total = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for i, link in enumerate(links, 1):
            try:
                rec = parse_struct_page(link)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total += 1
                print(f"[{i}/{len(links)}] {link} -> OK "
                      f"(public: {len(rec['public_variables'])}, vars: {len(rec['variables'])})")
            except Exception as e:
                print(f"[ERRO] {link}: {e}")
            time.sleep(SLEEP)
    print(f"Concluído. {total} registos gravados em {out_path}")

if __name__ == "__main__":
    main()
