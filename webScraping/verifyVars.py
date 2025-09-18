# validate_cuda_datafields.py
import json
import sys

def validate(path="../data/cuda_datafields.jsonl", show_examples=5):
    missing = {
        "url": [],
        "title": [],
        "description": [],
        "public_variables": [],
        "variables": [],
        # validação interna dos itens
        "public_variables.declaration": [],
        "variables.declaration": [],
        "variables.text": [],
    }

    total = 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            total += 1
            try:
                rec = json.loads(line)
            except Exception as e:
                print(f"[Linha {i}] ERRO JSON: {e}")
                continue

            url = rec.get("url") or f"[linha {i}]"

            if not rec.get("url"):
                missing["url"].append((i, url))
            if not rec.get("title"):
                missing["title"].append((i, url))
            if not rec.get("description"):
                missing["description"].append((i, url))

            # Public Variables (lista de dicts com 'declaration')
            pv = rec.get("public_variables")
            if not pv:
                missing["public_variables"].append((i, url))
            else:
                for idx, item in enumerate(pv, 1):
                    if not isinstance(item, dict) or not item.get("declaration"):
                        missing["public_variables.declaration"].append((i, f"{url} [item {idx}]"))

            # Variables (lista de dicts com 'declaration' e 'text')
            vs = rec.get("variables")
            if not vs:
                missing["variables"].append((i, url))
            else:
                for idx, item in enumerate(vs, 1):
                    if not isinstance(item, dict) or not item.get("declaration"):
                        missing["variables.declaration"].append((i, f"{url} [item {idx}]"))
                    if not isinstance(item, dict) or item.get("text") in (None, "", []):
                        missing["variables.text"].append((i, f"{url} [item {idx}]"))

    print(f"Verificados: {total} registos em {path}\n")
    print("Resumo por campo em falta:")
    for k, v in missing.items():
        print(f"  • {k}: {len(v)}")

    # Mostrar alguns exemplos por categoria (quando existir)
    print("\nExemplos:")
    any_examples = False
    for k, v in missing.items():
        if v:
            any_examples = True
            print(f"\n— {k} —")
            for i, u in v[:show_examples]:
                print(f"[Linha {i}] {u}")
    if not any_examples:
        print("Tudo preenchido ✅")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "../data/cuda_datafields.jsonl"
    validate(path)
