# merge_cuda_docs.py
# Junta:
#   ../data/cuda_concepts.jsonl   -> class = "concepts"
#   ../data/cuda_datafields.jsonl -> class = "datafields"
#   ../data/cuda_examples.jsonl   -> class = "examples"
#   ../data/cuda_functions.jsonl  -> class = "functions"
# em:
#   ../data/cuda_docs.jsonl
#
# Requisitos: pip install tqdm

import os
import json
from collections import OrderedDict
from tqdm import tqdm

SRC_FILES = {
    "../data/cuda_concepts.jsonl":   "concepts",
    "../data/cuda_datafields.jsonl": "datafields",
    "../data/cuda_examples.jsonl":   "examples",
    "../data/cuda_functions.jsonl":  "functions",
}

OUT_PATH = "../data/cuda_docs.jsonl"

def ordered_with_class(rec: dict, klass: str) -> OrderedDict:
    """
    Devolve um OrderedDict com 'url' e 'class' primeiro e o resto a seguir.
    Não remove nem altera campos existentes.
    """
    out = OrderedDict()
    out["url"] = rec.get("url", "")
    out["class"] = klass
    for k, v in rec.items():
        if k not in ("url", "class"):
            out[k] = v
    return out

def count_lines(path: str) -> int:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0

def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    # total para a barra global
    per_file_totals = {p: count_lines(p) for p in SRC_FILES}
    grand_total = sum(per_file_totals.values())

    total_written = 0
    per_file_written = {p: 0 for p in SRC_FILES}
    missing_files = [p for p, n in per_file_totals.items() if n == 0 and not os.path.exists(p)]

    with open(OUT_PATH, "w", encoding="utf-8") as fout, tqdm(total=grand_total, desc="Merging CUDA docs") as pbar:
        for path, klass in SRC_FILES.items():
            if per_file_totals[path] == 0 and not os.path.exists(path):
                continue

            with open(path, "r", encoding="utf-8") as fin:
                for i, line in enumerate(fin, 1):
                    line = line.strip()
                    if not line:
                        pbar.update(1)
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception as e:
                        # conta mesmo assim para não “perder” linhas na barra
                        pbar.update(1)
                        print(f"[WARN] {path}:{i} JSON inválido: {e}")
                        continue

                    merged = ordered_with_class(rec, klass)
                    fout.write(json.dumps(merged, ensure_ascii=False) + "\n")
                    total_written += 1
                    per_file_written[path] += 1
                    pbar.update(1)

            print(f"[OK] {path} -> {klass} | linhas: {per_file_totals[path]} | escritas: {per_file_written[path]}")

    print(f"\nConcluído. {total_written} registos gravados em {OUT_PATH}")
    if missing_files:
        print("Ficheiros em falta (ignorados):")
        for m in missing_files:
            print(f"  - {m}")

    # sanity check: mostram diferenças, se existirem
    diffs = [
        (p, per_file_totals[p], per_file_written[p])
        for p in SRC_FILES
        if per_file_totals[p] != per_file_written[p]
    ]
    if diffs:
        print("\n[Atenção] Mismatch linhas vs. escritas:")
        for p, tot, wrote in diffs:
            print(f"  - {p}: lidas={tot}, escritas={wrote}")

if __name__ == "__main__":
    main()
