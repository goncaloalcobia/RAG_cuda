# scrape_cuda_runtime_api.py
# pip install requests beautifulsoup4 lxml

import os, re, json, time
from typing import List, Dict, Optional, Tuple
from urllib.parse import urljoin, urlsplit, urlunsplit
import requests
from bs4 import BeautifulSoup, Tag

BASE = "https://docs.nvidia.com/cuda/cuda-runtime-api/"
INDEX = urljoin(BASE, "modules.html#modules")
UA = {"User-Agent": "CUDA-RAG/modules-2.0"}
SLEEP = 0.15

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
    # junta parágrafos com "\n " como pediste
    chunks = [c for c in (clean(x) for x in chunks) if c]
    return "\n ".join(chunks)

def dedupe(chunks: List[str]) -> List[str]:
    seen = set()
    out = []
    for c in chunks:
        if not c:
            continue
        key = c.lower()
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out

def with_anchor(base_url: str, anchor: Optional[str]) -> str:
    if not anchor:
        return base_url
    parts = list(urlsplit(base_url))
    parts[3] = ""  # remove query
    parts[4] = anchor  # set fragment
    return urlunsplit(parts)

# ----------------- navegação -----------------

def get_module_links() -> List[str]:
    soup = fetch(INDEX)
    links = [urljoin(BASE, a["href"]) for a in soup.select("a[href^='group__CUDART']")]
    return sorted(set(links))

def group_title(soup: BeautifulSoup) -> str:
    h = soup.select_one("h2.topictitle2") or soup.find("h1") or soup.find("h2")
    return clean(h.get_text(" ", strip=True)) if h else "Unknown Group"

def find_all_dl_blocks(soup: BeautifulSoup) -> List[Tuple[str, Tag]]:
    """
    Varre o artigo e devolve blocos (tipo, dl) onde tipo ∈ {"functions", "enumerations"}.
    Cada bloco é um <dl class="description"> cujo <h3.sectiontitle> anterior indica a secção.
    """
    out: List[Tuple[str, Tag]] = []
    for h in soup.select("h3.sectiontitle"):
        sec = clean(h.get_text()).lower()
        if sec in ("functions", "enumerations"):
            dl = h.find_next("dl", class_="description")
            if dl:
                out.append((sec, dl))
    # fallback: algumas páginas têm só um dl.description
    if not out:
        dl = soup.find("dl", class_="description")
        if dl:
            # heurística: se tiver .enum-members dentro, tratamos como enumerations, senão functions
            sec = "enumerations" if dl.select_one(".enum-members, dl.enumerator") else "functions"
            out.append((sec, dl))
    return out

# ----------------- parsing: FUNCTIONS -----------------

def extract_signature_and_name(dt: Tag) -> Tuple[str, str]:
    signature = clean(dt.get_text(" ", strip=True))
    m = re.search(r"([A-Za-z_]\w*)\s*\(", signature)
    fname = m.group(1) if m else signature
    return signature, fname

def section_title(div_section: Tag) -> str:
    h = div_section.find(["h6", "h5", "h4"])
    if h:
        return clean(h.get_text())
    # classes específicas
    if div_section.find(class_=re.compile(r"parameter_header", re.I)): return "Parameters"
    if div_section.find(class_=re.compile(r"return_header", re.I)): return "Returns"
    if div_section.find(class_=re.compile(r"description_header", re.I)): return "Description"
    # fallback textual
    txt = clean(div_section.get_text(" ", strip=True))
    for key in ("Parameters", "Returns", "Description", "Notes", "Note", "Deprecated"):
        if txt.lower().startswith(key.lower()):
            return key
    return ""

def extract_parameters(div_section: Tag) -> List[str]:
    items: List[str] = []
    table = div_section.find("table", class_=re.compile(r"table-display-params"))
    if table:
        for tr in table.select("tr"):
            tds = tr.find_all(["td", "th"])
            if len(tds) >= 2:
                pname = clean(tds[0].get_text())
                pdesc = clean(tds[1].get_text())
                if pname or pdesc:
                    items.append(f"{pname} — {pdesc}".strip(" —"))
        if items:
            return items
    dl = div_section.find("dl")
    if dl:
        for dt in dl.find_all("dt"):
            dd = dt.find_next_sibling("dd")
            pname, pdesc = clean(dt.get_text()), clean(dd.get_text() if dd else "")
            if pname or pdesc:
                items.append(f"{pname} — {pdesc}".strip(" —"))
        if items:
            return items
    # fallback: linhas "name - desc"
    for line in clean(div_section.get_text("\n", strip=True)).split("\n"):
        m = re.match(r"\s*([A-Za-z_]\w*)\s*[-–—:]\s*(.+)", line)
        if m:
            items.append(f"{m.group(1)} — {clean(m.group(2))}")
    return items

def extract_returns(div_section: Tag) -> str:
    p = div_section.find("p", class_=re.compile(r"return"))
    if p:
        return clean(p.get_text())
    links = [clean(a.get_text()) for a in div_section.select("a")]
    text = ", ".join([t for t in links if t])
    if text:
        return text
    return clean(div_section.get_text())

def extract_desc_full(div_section: Tag) -> str:
    """
    Captura a descrição COMPLETA, preservando a ordem visual:
      - inclui parágrafos simples, listas, subnotas, 'Note:', 'Deprecated', 'See also', etc.
      - resolve links como texto (anchor text).
      - separa blocos com '\\n '.
    """
    chunks: List[str] = []

    # cabeçalhos relevantes (p.ex. "Deprecated", "Description", "Note", "See also")
    for h in div_section.select("h6, h5, h4"):
        t = clean(h.get_text())
        if t:
            chunks.append(t)

    # parágrafos normais e notas
    for p in div_section.select("p"):
        t = clean(p.get_text(" ", strip=True))
        if t:
            chunks.append(t)

    # listas
    for li in div_section.select("ul li, ol li"):
        t = clean(li.get_text(" ", strip=True))
        if t:
            chunks.append(t)

    # se não apanhou nada, usar fallback “cru”
    if not chunks:
        raw = clean(div_section.get_text(" ", strip=True))
        return raw

    return para_join(dedupe(chunks))

def anchor_for_entry(dt: Tag, dd: Tag) -> Optional[str]:
    a = dd.find("a", attrs={"name": re.compile(r"^group__CUDART")})
    if a and a.has_attr("name"):
        return a["name"]
    a = dt.find("a", attrs={"name": re.compile(r"^group__CUDART")})
    if a and a.has_attr("name"):
        return a["name"]
    any_anchor = dd.find(attrs={"id": re.compile(r"^group__CUDART")}) or dt.find(attrs={"id": re.compile(r"^group__CUDART")})
    if any_anchor and any_anchor.has_attr("id"):
        return any_anchor["id"]
    return None

def parse_function_dd(dd: Tag) -> Dict[str, object]:
    params: List[str] = []
    returns = ""
    description_parts: List[str] = []

    for sec in dd.select("div.section"):
        title = section_title(sec).lower()
        if title == "parameters":
            params = extract_parameters(sec)
        elif title == "returns":
            returns = extract_returns(sec)
        else:
            # junta tudo o que for conteúdo descritivo (Description, Notes, Deprecated, See also, etc.)
            desc_piece = extract_desc_full(sec)
            if desc_piece:
                description_parts.append(desc_piece)

    description = para_join([p for p in description_parts if p])

    return {
        "parameters": params,
        "returns": returns,
        "description": description,
    }

# ----------------- parsing: ENUMERATIONS -----------------

def parse_enum_values(dd_enum: Tag) -> List[Dict[str, str]]:
    """
    Extrai valores de um bloco <dl class="enumerator">…
    Tenta mapear:
      name (= value opcional)
      text (descrição em baixo)
    """
    out: List[Dict[str, str]] = []
    enum_dl = dd_enum.find("dl", class_="enumerator")
    if not enum_dl:
        # alguns casos vêm só como uma sequência de <dd> dentro do section
        enum_dl = dd_enum

    # caso típico: <dt>NAME = 1</dt><dd>descrição…</dd>
    dts = enum_dl.find_all("dt")
    dds = enum_dl.find_all("dd")
    if dts and dds:
        for dt in dts:
            name_line = clean(dt.get_text(" ", strip=True))
            name = name_line
            value = ""
            m = re.match(r"(.+?)\s*=\s*([^,; ]+)", name_line)
            if m:
                name = clean(m.group(1))
                value = clean(m.group(2))
            # o dd mais próximo a seguir a este dt
            dd = dt.find_next_sibling("dd")
            text = clean(dd.get_text(" ", strip=True)) if dd else ""
            out.append({"name": name, "value": value, "text": text})
        return out

    # fallback: só <dd> com linhas “NAME = X” e a seguir a descrição
    blocks = []
    cur = []
    for child in enum_dl.find_all("dd", recursive=False):
        t = clean(child.get_text(" ", strip=True))
        if not t:
            continue
        # se parece começar com NAME (= val), inicia novo bloco
        if re.match(r"^[A-Za-z_]\w*(\s*=\s*[^ ]+)?$", t) and cur:
            blocks.append(cur)
            cur = [t]
        else:
            cur.append(t)
    if cur:
        blocks.append(cur)

    for b in blocks:
        head = b[0]
        rest = " ".join(b[1:]).strip()
        name = head
        value = ""
        m = re.match(r"^([A-Za-z_]\w*)\s*=\s*([^ ]+)$", head)
        if m:
            name = m.group(1)
            value = m.group(2)
        out.append({"name": name, "value": value, "text": rest})
    return out

def parse_enumeration(dt: Tag, dd: Tag, page_url: str) -> Dict:
    # assinatura "enum NAME"
    sig = clean(dt.get_text(" ", strip=True))
    # descrição introdutória acima da lista de valores
    intro_chunks: List[str] = []
    for sec in dd.select("div.section"):
        # parar ao chegar à área dos valores
        if sec.find(class_=re.compile(r"enumerator_header")) or sec.find("dl", class_="enumerator"):
            break
        tps = [clean(p.get_text()) for p in sec.select("p, li") if clean(p.get_text())]
        if tps:
            intro_chunks.extend(tps)
    description = para_join(dedupe(intro_chunks)) or sig

    # valores
    sec_values = None
    for sec in dd.select("div.section"):
        if sec.find(class_=re.compile(r"enumerator_header")) or sec.find("dl", class_="enumerator"):
            sec_values = sec
            break
    if not sec_values:
        sec_values = dd  # fallback
    values = parse_enum_values(sec_values)

    anchor = anchor_for_entry(dt, dd)

    return {
        "url": with_anchor(page_url.split("#")[0], anchor),
        "type": "enumeration",
        "title": "",  # preenchido no main
        "description": description,
        "values": values,
    }

# ----------------- main de um grupo -----------------

def scrape_group(group_url: str) -> List[Dict]:
    soup = fetch(group_url)
    title = group_title(soup)
    results: List[Dict] = []

    for block_type, dl in find_all_dl_blocks(soup):
        dts = dl.find_all("dt", class_="description")
        dds = dl.find_all("dd", class_="description")
        for dt, dd in zip(dts, dds):
            if block_type == "enumerations" or dd.select_one(".enum-members, dl.enumerator"):
                # ENUMERATION
                enum_rec = parse_enumeration(dt, dd, group_url)
                enum_rec["title"] = title
                results.append(enum_rec)
            else:
                # FUNCTION
                signature, fname = extract_signature_and_name(dt)
                anchor = anchor_for_entry(dt, dd)
                payload = parse_function_dd(dd)
                results.append({
                    "url": with_anchor(group_url.split("#")[0], anchor),
                    "type": "function",
                    "title": title,
                    "function_name": fname,
                    "signature": signature,
                    "parameters": payload["parameters"],
                    "returns": payload["returns"],
                    "description": payload["description"],
                })
    return results

# ----------------- run -----------------

def main():
    os.makedirs("../data", exist_ok=True)
    all_recs: List[Dict] = []
    groups = get_module_links()
    print(f"Groups: {len(groups)}")
    for i, g in enumerate(groups, 1):
        try:
            recs = scrape_group(g)
            all_recs.extend(recs)
            n_fun = sum(1 for r in recs if r["type"] == "function")
            n_enum = sum(1 for r in recs if r["type"] == "enumeration")
            print(f"[{i}/{len(groups)}] {g} -> {n_fun} functions, {n_enum} enumerations")
        except Exception as e:
            print(f"[ERRO] {g}: {e}")
        time.sleep(SLEEP)

    out_path = "../data/cuda_functions.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"OK. {len(all_recs)} registos gravados em {out_path}")

if __name__ == "__main__":
    main()
