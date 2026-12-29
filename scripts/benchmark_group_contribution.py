"""Gani 法・Joback 法を実測の気相 ΔHf° と比べ、構造ごとの誤差を出す.

src/thermochemistry.py の _GC_WEAK_SPOTS (外れやすい構造と不確かさ) を見直すときに使う。
アプリの動作には不要。追加で chemicals パッケージが必要 (pip install chemicals)。約 1 分かかる。

    python scripts/benchmark_group_contribution.py

参照値は ATcT、または NIST WebBook の値のうち CRC・TRC・API TDB・JANAF のどれかと 10 kJ/mol 以内で一致するもの。
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import thermochemistry as T  # noqa: E402

ELEMENTS = {"H", "C", "N", "O", "F", "S", "Cl", "Br", "I", "P"}


def references() -> list[tuple[str, str, float]]:
    """[(名称, SMILES, ΔHf° kJ/mol), ...]"""
    from chemicals import reaction as R
    from chemicals.identifiers import search_chemical
    R.Hfg("64-17-5")        # データ表を読み込ませる
    tables = [v for k, v in vars(R).items() if k.startswith("Hfg_") and hasattr(v, "columns")]
    out = []
    for cas in sorted({c for t in tables for c in t.index}):
        hf = {m: R.Hfg(cas, method=m) / 1000 for m in R.Hfg_methods(cas)}
        if "ATCT_G" in hf:
            ref = hf["ATCT_G"]
        elif "WEBBOOK" in hf and any(abs(hf["WEBBOOK"] - hf[m]) <= 10 for m in ("CRC", "TRC", "API_TDB_G", "JANAF") if m in hf):
            ref = hf["WEBBOOK"]
        else:
            continue
        try:
            chem = search_chemical(cas)
        except ValueError:
            continue
        mol = Chem.MolFromSmiles(chem.smiles or "")
        if mol is None or len(Chem.GetMolFrags(mol)) > 1 or not 3 <= mol.GetNumHeavyAtoms() <= 22:
            continue
        atoms = list(mol.GetAtoms())
        if any(a.GetNumRadicalElectrons() or a.GetSymbol() not in ELEMENTS for a in atoms) or Chem.GetFormalCharge(mol):
            continue
        out.append((chem.common_name, chem.smiles, ref))
    return out


def errors(item: tuple[str, str, float]) -> dict:
    name, smi, ref = item
    out = {"name": name, "smiles": smi}
    for method, fn in (("Gani法", T._estimate_gani), ("Joback法", T._estimate_joback)):
        try:
            hf = fn(smi)
        except Exception:
            hf = None
        out[method] = None if hf is None else hf - ref
    return out


def main() -> None:
    refs = references()
    with Pool(3) as p:
        rows = p.map(errors, refs, chunksize=10)
    mols = {r["smiles"]: Chem.MolFromSmiles(r["smiles"]) for r in rows}
    print(f"参照 {len(rows)} 化合物")
    for method in T.GROUP_METHODS:
        pool = [(r["smiles"], abs(r[method])) for r in rows if r[method] is not None]
        inside = [e <= T._gc_reliability(Chem.MolToSmiles(mols[s]), "", method)[0] for s, e in pool]
        print(f"\n{method}: {len(pool)} 化合物、誤差の中央値 {np.median([e for _, e in pool]):.1f} kJ/mol、"
              f"現在の不確かさの範囲内 {100 * np.mean(inside):.0f}%")
        # 誤差の大きい構造から順に割り当てる (1 化合物を 2 回数えない)
        for label, patt, uncs in sorted(T._GC_WEAK_PATTERNS, key=lambda x: -x[2][method]):
            hit = [e for s, e in pool if mols[s].HasSubstructMatch(patt)]
            pool = [(s, e) for s, e in pool if not mols[s].HasSubstructMatch(patt)]
            stat = f"68% が {np.percentile(hit, 68):6.1f} 以内" if len(hit) >= 3 else "データ不足"
            print(f"  {label:<24} n={len(hit):3d}  {stat}  (設定 {uncs[method]:.0f})")
        rest = [e for _, e in pool]
        print(f"  {'上のどれも含まない':<24} n={len(rest):3d}  68% が {np.percentile(rest, 68):6.1f} 以内、90% が "
              f"{np.percentile(rest, 90):.1f} 以内  (設定 {T.METHOD_UNCERTAINTY[method]:.0f})")


if __name__ == "__main__":
    main()
