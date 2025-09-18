# validate_cuda_jsonl.py
import json

def validate(path="../data/cuda_functions.jsonl"):
    missing = {
        "url": [],
        "title": [],
        "function_name": [],
        "signature": [],
        "parameters": [],
        "returns": [],
        "description": [],
        "values": []
    }

    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            try:
                rec = json.loads(line)
            except Exception as e:
                print(f"[Linha {i}] ERRO JSON: {e}")
                continue

            url = rec.get("url", f"[linha {i}]")

            if not rec.get("url"): 
                missing["url"].append((i, url))
            if not rec.get("title"): 
                missing["title"].append((i, url))

            if rec.get("type") == "function":
                if not rec.get("function_name"): 
                    missing["function_name"].append((i, url))
                if not rec.get("signature"): 
                    missing["signature"].append((i, url))
                if not rec.get("parameters"): 
                    missing["parameters"].append((i, url))
                if not rec.get("returns"): 
                    missing["returns"].append((i, url))
                if not rec.get("description"): 
                    missing["description"].append((i, url))

            elif rec.get("type") == "enumeration":
                if not rec.get("description"): 
                    missing["description"].append((i, url))
                if not rec.get("values"): 
                    missing["values"].append((i, url))

    print("Resumo por campo em falta:")
    for k, v in missing.items():
        print(f"  • {k}: {len(v)}")

    print("\nExemplos:")
    for k, v in missing.items():
        if v:
            for i, u in v[:5]:
                print(f"[Linha {i}] {u} -> {k} vazio")
            break  # só mostra exemplos de 1 categoria p/ não poluir

if __name__ == "__main__":
    validate()
