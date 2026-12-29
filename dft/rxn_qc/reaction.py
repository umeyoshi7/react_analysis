"""分子ごとの計算結果から反応熱と、未知の ΔHf° を求める."""
from __future__ import annotations

import math

from rdkit import Chem

from hf_dft.units import HARTREE_TO_KJ

from .job import Job, Reaction
from .thermo import cp_J, h_corr_kJ

T0 = 298.15
BASE_UNCERTAINTY_KJ = 15.0      # DFT の平均値の不確かさ。検証 18 反応の誤差の二乗平均平方根 (14.7 kJ/mol) に合わせた
CHECK_UNCERTAINTY_KJ = 6.0      # check_level (CCSD(T) 系) の目安。基底が小さいと外れる
SPREAD_LIMIT_KJ = 10.0          # 汎関数どうしの差がこれを超えたら検算を勧める

# 反応の前後で数が変わると、2 種の汎関数がそろって外れる基。(名前, SMARTS, 不確かさ, 検証での外れ方)
_DFT_WEAK_SPOTS = [
    ("ニトロ基", "[N+](=O)[O-]", 45.0, "ニトロベンゼンの還元では発熱を 42 kJ/mol 小さく見積もった"),
    ("ニトリル", "[CX2]#[NX1]", 30.0, "アセトニトリルの水和では発熱を 28 kJ/mol 大きく見積もった"),
]


def _weak_spots(r: Reaction) -> list[tuple[str, float, str]]:
    found = []
    for name, smarts, unc, note in _DFT_WEAK_SPOTS:
        patt = Chem.MolFromSmarts(smarts)
        change = sum(nu * len(Chem.MolFromSmiles(c.smiles).GetSubstructMatches(patt)) for nu, c in r.terms())
        if abs(change) > 1e-9:
            found.append((name, unc * abs(change), note))
    return found


def combine(r: Reaction, job: Job, states: dict[str, dict]) -> dict:
    scale, terms = job.settings.frequency_scale, r.terms()

    def corr(T: float) -> float:
        return sum(nu * h_corr_kJ(st["freqs_cm"], len(st["symbols"]), st["linear"], scale, T)
                   for nu, st in ((nu, states[c.smiles]) for nu, c in terms))

    h298 = corr(T0)
    levels = job.levels + ([job.check_level] if r.check else [])
    dH = {lv: sum(nu * states[c.smiles]["energies"][lv] for nu, c in terms) * HARTREE_TO_KJ + h298 for lv in levels}
    dft = [dH[lv] for lv in job.levels]
    spread = max(dft) - min(dft)
    warnings: list[str] = []

    if r.check:
        value, unc = dH[job.check_level], CHECK_UNCERTAINTY_KJ
        if abs(value - sum(dft) / len(dft)) > 15:
            warnings.append("検算の値と DFT の平均が 15 kJ/mol を超えて違います。配座と構造を確認してください。")
    else:
        value, unc = sum(dft) / len(dft), math.hypot(BASE_UNCERTAINTY_KJ, spread / 2)
        for name, weak_unc, note in _weak_spots(r):
            unc = max(unc, weak_unc)
            warnings.append(f"{name}の数が変わる反応は、この計算レベルでは大きく外れることがあります ({note})。"
                            "check: true での検算か、文献値・実測値での確認が必要です。")
        if len(dft) < 2:
            warnings.append("計算レベルが 1 種類だけなので、汎関数による差を確認できていません。")
        if spread > SPREAD_LIMIT_KJ:
            warnings.append(f"計算レベルによる差が {spread:.0f} kJ/mol あります。check: true で検算してください。")
    if abs(value) <= unc:
        warnings.append("不確かさの範囲に 0 を含むため、発熱か吸熱かを判定できません。")
    for _, c in terms:
        if states[c.smiles]["n_imag"]:
            warnings.append(f"{c.name}: 虚振動が残っています。この構造の値は使わないでください。")

    cp = {c.smiles: cp_J(states[c.smiles]["freqs_cm"], len(states[c.smiles]["symbols"]),
                         states[c.smiles]["linear"], scale, T0) for _, c in terms}
    out = {
        "id": r.id, "name": r.name, "phase": "gas",
        "dH298_kJ_mol": value, "uncertainty_kJ": unc, "dH298_by_level": dH, "spread_kJ": spread,
        "thermal_correction_kJ": h298, "dCp298_J_molK": sum(nu * cp[c.smiles] for nu, c in terms),
        "checked": r.check, "warnings": list(dict.fromkeys(warnings)),
        "species": [{"nu": nu, "name": c.name, "smiles": c.smiles, "cp298_J_molK": cp[c.smiles]} for nu, c in terms],
    }
    if abs(job.temperature_K - T0) > 0.01:
        out["temperature_K"] = job.temperature_K
        out["dH_T_kJ_mol"] = value + corr(job.temperature_K) - h298
    if r.dH_ref_kJ_mol is not None:
        out["dH_ref_kJ_mol"] = r.dH_ref_kJ_mol
        out["error_kJ"] = value - r.dH_ref_kJ_mol
    derived = derive_hf(r, value, unc, job)
    if derived:
        out["app_input"] = derived
    return out


def derive_hf(r: Reaction, dH: float, unc: float, job: Job) -> dict | None:
    """hf_kJ_mol が 1 つだけ未知なら、反応熱と既知の値から逆算する."""
    terms = r.terms()
    unknown = {c.smiles for _, c in terms if c.hf_kJ_mol is None}
    if len(unknown) != 1:
        return None
    smi = unknown.pop()
    nu = sum(n for n, c in terms if c.smiles == smi)
    if abs(nu) < 1e-9:
        return None
    known = [(n, c) for n, c in terms if c.smiles != smi]
    hf = (dH - sum(n * c.hf_kJ_mol for n, c in known)) / nu
    var = unc ** 2 + sum((n * c.uncertainty_kJ) ** 2 for n, c in known)
    name = next(c.name for _, c in terms if c.smiles == smi)
    level = job.check_level if r.check else " と ".join(job.levels) + (" の平均" if len(job.levels) > 1 else "")
    return {"smiles": smi, "name": name, "hf_kJ_mol": round(hf, 1), "uncertainty_kJ": round(math.sqrt(var) / abs(nu), 1),
            "note": f"Psi4 {level}、反応 {r.id} から逆算"}
