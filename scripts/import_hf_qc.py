"""dft/ の計算結果 (results.json) を、アプリが読む data/hf_qc.csv に取り込む.

    python scripts/import_hf_qc.py results.json [results2.json ...]
    python scripts/import_hf_qc.py results.json --dry-run     # 書き込まずに内容だけ表示

rxn_qc (Psi4, 反応熱から逆算した値) と hf_dft (PySCF, 校正済みの値) のどちらの results.json も読める。
同じ化合物があれば新しい値で置き換える。虚振動が残った結果と、不確かさが大きすぎる結果は取り込まない。
gs:// にある結果は、先に gcloud storage cp で手元に持ってくる。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import inchi

OUT = Path(__file__).resolve().parent.parent / "data" / "hf_qc.csv"
FIELDS = ["inchikey", "smiles", "name", "hf_kJ_mol", "uncertainty_kJ", "hvap_kJ_mol", "source"]
MAX_UNCERTAINTY_KJ = 30.0


def rows_from(payload: dict) -> tuple[list[dict], list[str]]:
    """(取り込む行, 取り込まなかった理由)."""
    rows, skipped = [], []
    for r in payload.get("results", []):
        a = r.get("app_input")
        if not a:
            skipped.append(f"{r['id']}: " + (r.get("error") or "ΔHf° がありません (rxn_qc では hf_kJ_mol を 1 つだけ空けます)"))
            continue
        if any("虚振動が残って" in w for w in r.get("warnings", [])):
            skipped.append(f"{r['id']}: 虚振動が残っています")
            continue
        if a["uncertainty_kJ"] > MAX_UNCERTAINTY_KJ:
            skipped.append(f"{r['id']}: 不確かさ ±{a['uncertainty_kJ']:.0f} kJ/mol が大きすぎます (上限 {MAX_UNCERTAINTY_KJ:.0f})")
            continue
        mol = Chem.MolFromSmiles(a["smiles"])
        rows.append({
            "inchikey": inchi.MolToInchiKey(mol), "smiles": Chem.MolToSmiles(mol),
            "name": a.get("name") or r.get("name") or r["id"], "hf_kJ_mol": round(a["hf_kJ_mol"], 1),
            "uncertainty_kJ": round(a["uncertainty_kJ"], 1), "hvap_kJ_mol": "",
            "source": f"{a['note']} (ジョブ {payload.get('job_name', '?')})",
        })
    return rows, skipped


def merge(path: Path, new: list[dict]) -> dict[str, dict]:
    table: dict[str, dict] = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            table = {row["inchikey"]: row for row in csv.DictReader(f)}
    table.update({row["inchikey"]: row for row in new})
    return table


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    new: list[dict] = []
    for p in a.results:
        rows, skipped = rows_from(json.loads(p.read_text(encoding="utf-8")))
        new += rows
        for s in skipped:
            print(f"除外 {s}")
    for row in new:
        print(f"取込 {row['name']} {row['smiles']}: {row['hf_kJ_mol']:+.1f} ± {row['uncertainty_kJ']:.1f} kJ/mol")
    if a.dry_run or not new:
        print("書き込みませんでした")
        return 0
    table = merge(a.out, new)
    with a.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(table.values())
    print(f"{a.out} に {len(new)} 件を書き込みました (合計 {len(table)} 件)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
