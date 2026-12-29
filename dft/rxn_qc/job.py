"""ジョブ定義 (YAML) の読み込み・検査・所要時間の見積もり."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field

import yaml
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from hf_dft import storage


@dataclass
class Settings:
    """計算の条件. ここを変えると計算済みの分子も計算し直す."""
    geometry: str = "b3lyp-d3bj/def2-svp"     # 構造最適化
    frequency: str = "hf/def2-svp"            # 振動数 (この手法で最適化した構造で計算)
    frequency_scale: float = 0.90             # 振動数の倍率 (HF 用)
    n_conformers: int = 30                    # RDKit で作る配座数
    n_keep: int = 3                           # DFT で比べる配座数


@dataclass
class Compound:
    smiles: str                    # 正規化済み
    name: str
    coeff: float
    hf_kJ_mol: float | None = None
    uncertainty_kJ: float = 1.0


@dataclass
class Reaction:
    id: str
    name: str
    reactants: list[Compound]
    products: list[Compound]
    check: bool = False                    # check_level でも計算するか
    dH_ref_kJ_mol: float | None = None     # 検証用の文献値

    def terms(self) -> list[tuple[float, Compound]]:
        return [(c.coeff, c) for c in self.products] + [(-c.coeff, c) for c in self.reactants]


@dataclass
class Job:
    job_name: str
    settings: Settings
    levels: list[str]
    check_level: str | None
    temperature_K: float
    resources: dict
    reactions: list[Reaction]
    raw: dict = field(default_factory=dict)

    def species(self) -> dict[str, list[str]]:
        """計算する分子 (正規化 SMILES) → 必要なエネルギーの計算レベル."""
        out: dict[str, list[str]] = {}
        for r in self.reactions:
            for _, c in r.terms():
                need = out.setdefault(c.smiles, list(self.levels))
                if r.check and self.check_level and self.check_level not in need:
                    need.append(self.check_level)
        return out

    def key(self, smiles: str) -> str:
        """計算済みデータのファイル名. 分子と計算条件で決まる."""
        text = json.dumps([smiles, asdict(self.settings)], sort_keys=True)
        formula = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles))
        return f"{formula}_{hashlib.sha1(text.encode()).hexdigest()[:10]}"


def canonical(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"無効な SMILES: {smiles}")
    if len(Chem.GetMolFrags(mol)) > 1 or Chem.GetFormalCharge(mol) != 0:
        raise ValueError(f"塩・溶媒和物・イオンは対象外です。フリー体 (中性の単一分子) を指定してください: {smiles}")
    canon = Chem.MolToSmiles(mol)
    return "[O][O]" if canon == "O=O" else canon      # 酸素分子は三重項で計算する


def multiplicity(smiles: str) -> int:
    return sum(a.GetNumRadicalElectrons() for a in Chem.MolFromSmiles(smiles).GetAtoms()) + 1


def _compound(x) -> Compound:
    if isinstance(x, str):
        x = {"smiles": x}
    smi = canonical(x["smiles"])
    hf = x.get("hf_kJ_mol")
    return Compound(smi, x.get("name") or smi, float(x.get("coeff", 1.0)),
                    None if hf is None else float(hf), float(x.get("uncertainty_kJ", 1.0)))


def _atoms(compounds: list[Compound]) -> Counter:
    total: Counter = Counter()
    for c in compounds:
        for a in Chem.AddHs(Chem.MolFromSmiles(c.smiles)).GetAtoms():
            total[a.GetSymbol()] += c.coeff
    return total


def _check_balance(r: Reaction) -> None:
    left, right = _atoms(r.reactants), _atoms(r.products)
    diff = {e: right[e] - left[e] for e in set(left) | set(right) if abs(right[e] - left[e]) > 1e-6}
    if diff:
        detail = ", ".join(f"{e}: {d:+g}" for e, d in sorted(diff.items()))
        raise ValueError(f"{r.id}: 反応の前後で原子数が合いません (生成物 − 反応物 = {detail})")


def parse(raw: dict) -> Job:
    if not raw.get("reactions"):
        raise ValueError("reactions がありません")
    reactions = []
    for x in raw["reactions"]:
        if not x.get("id") or not x.get("reactants") or not x.get("products"):
            raise ValueError(f"reactions の各要素に id, reactants, products が必要です: {x}")
        ref = x.get("dH_ref_kJ_mol")
        r = Reaction(str(x["id"]), x.get("name") or str(x["id"]), [_compound(c) for c in x["reactants"]],
                     [_compound(c) for c in x["products"]], bool(x.get("check", False)),
                     None if ref is None else float(ref))
        _check_balance(r)
        if r.check and any(multiplicity(c.smiles) > 1 for _, c in r.terms()):
            raise ValueError(f"{r.id}: 酸素などの開殻分子を含む反応では check: true を使えません")
        reactions.append(r)
    ids = [r.id for r in reactions]
    if len(set(ids)) != len(ids):
        raise ValueError("reactions の id が重複しています")
    levels = [str(v).lower() for v in raw.get("levels") or ["b3lyp-d3bj/def2-tzvp", "wb97x-d/def2-tzvp"]]
    check = raw.get("check_level")
    if any(r.check for r in reactions) and not check:
        raise ValueError("check: true の反応がありますが、check_level が指定されていません")
    return Job(str(raw.get("job_name", "rxn-qc")), Settings(**(raw.get("settings") or {})), levels,
               str(check).lower() if check else None, float(raw.get("temperature_K", 298.15)),
               dict(raw.get("resources") or {}), reactions, raw)


def load(path: str) -> Job:
    return parse(yaml.safe_load(storage.read_text(path)) or {})


# ---------------------------------------------------------------- 見積もり

_NBF_SVP = {"H": 5, "Li": 9, "B": 14, "C": 14, "N": 14, "O": 14, "F": 14, "Na": 15, "Si": 18, "P": 18,
            "S": 18, "Cl": 18, "Br": 32}

# Vertex AI カスタムジョブの東京リージョン価格 (USD/h, オンデマンド, 2026-12 に価格ページで確認。ディスク等は別)
TOKYO_USD_PER_H = {"n2-highcpu-32": (32, 1.694), "n2-standard-32": (32, 2.292), "n2-highmem-32": (32, 3.090)}


def basis_size(smiles: str) -> int:
    return sum(_NBF_SVP.get(a.GetSymbol(), 32) for a in Chem.AddHs(Chem.MolFromSmiles(smiles)).GetAtoms())


def species_minutes(smiles: str, threads: int) -> float:
    """1 分子の所要時間 (分) の目安.

    ノート PC 4 スレッドでの実測 (アセトアミノフェン 199 基底関数で約 25 分、酢酸 76 基底関数で約 2 分) からの外挿。
    check_level の時間は含まない。
    """
    return 25.0 * (basis_size(smiles) / 199) ** 2.7 * (4 / threads) ** 0.7


def estimate(job: Job, machine: str) -> str:
    vcpu, usd = TOKYO_USD_PER_H.get(machine, (int(job.resources.get("threads", 4)), None))
    workers = max(1, int(job.resources.get("workers", 1)))
    threads = max(1, int(job.resources.get("threads", vcpu)) // workers)
    minutes = {s: species_minutes(s, threads) for s in job.species()}
    total = max(sum(minutes.values()) / workers, max(minutes.values()))
    lines = [f"反応 {len(job.reactions)} 件、分子 {len(minutes)} 個、同時に {workers} 個 (各 {threads} スレッド)"]
    for s, t in sorted(minutes.items(), key=lambda x: -x[1])[:5]:
        lines.append(f"  {s[:60]}: {basis_size(s)} 基底関数 (SVP)、約 {t:.0f} 分")
    lines.append(f"合計 約 {math.ceil(total)} 分 (目安。実際は 1/2〜3 倍)")
    if usd:
        lines.append(f"{machine} (東京、オンデマンド): 約 {total / 60 * usd:.2f} USD (ディスク等は別)")
    if job.check_level and any(r.check for r in job.reactions):
        lines.append(f"check_level ({job.check_level}) の時間は含みません。分子が大きいと、これが大半を占めます。")
    return "\n".join(lines)
