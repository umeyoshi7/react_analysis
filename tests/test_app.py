"""反応熱の推算と画面のテスト.

    python tests/test_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import thermochemistry as T  # noqa: E402

APAP = "CC(=O)Nc1ccc(O)cc1"
AMIDATION = next(k for k in T.REACTION_TEMPLATES if "アセトアミノフェン" in k)


def _rxn(reactants: list[str], products: list[str]) -> T.ReactionHeatResult:
    return T.calc_reaction_heat([(1.0, s, None) for s in reactants], [(1.0, s, None) for s in products])


def test_acetaminophen_synthesis_is_exothermic():
    r = _rxn(["Nc1ccc(O)cc1", "CC(=O)OC(C)=O"], [APAP, "CC(=O)O"])
    assert -57 <= r.delta_H_kJ_mol <= -48, r.delta_H_kJ_mol
    assert {c.method for _, c in r.reactant_results + r.product_results} == {"文献値"}
    assert not T.safety_cautions(r)


def test_anilide_without_literature_value_is_flagged():
    # フェナセチン (文献値の表にない N-アリールアミド)
    c = T.get_hf("CCOc1ccc(NC(C)=O)cc1")
    assert c.method == "Gani法" and c.uncertainty_kJ == 75 and "アシル化の発熱を小さく" in c.warnings[0]
    r = _rxn(["CCOc1ccc(N)cc1", "CC(=O)OC(C)=O"], ["CCOc1ccc(NC(C)=O)cc1", "CC(=O)O"])
    notes = " ".join(T.safety_cautions(r))
    assert "判定できません" in notes and "基団寄与法" in notes


def test_weak_spots():
    def u(smi, method="Gani法"):
        return T._gc_reliability(smi, "", method)
    assert u("CCCCCO") == (10.0, []) and u("CCCCCO", "Joback法") == (25.0, [])
    assert u("c1ccc(C(=O)Nc2ccccc2)cc1")[0] == 25                     # ベンズアニリドは専用の基団がある
    for smi, unc in (("CCC1CC1", 110), ("CC[N+](=O)[O-]", 105), ("CCOOCC", 225), ("CCC(=O)Cl", 100), ("CCNN", 280)):
        got, warns = u(smi)
        assert got == unc and len(warns) == 1, (smi, got)
    assert u("CCCCCl") == (25.0, [])                                  # 警告を出すほどではない


def test_qc_table_is_used_after_literature():
    smi = "CCOc1ccc(NC(C)=O)cc1"
    key = T.inchi.MolToInchiKey(T.Chem.MolFromSmiles(smi))
    lit = T.inchi.MolToInchiKey(T.Chem.MolFromSmiles(APAP))
    T._QC_DB.update({key: (-300.0, "フェナセチン", 12.0, None), lit: (0.0, "x", 1.0, None)})
    try:
        c = T.get_hf(smi)
        assert (c.method, c.hf_kJ_mol, c.uncertainty_kJ, c.warnings) == ("量子化学", -300.0, 12.0, [])
        assert T.get_hf(APAP).method == "文献値"
    finally:
        T._QC_DB.pop(key), T._QC_DB.pop(lit)


def test_all_templates_still_work():
    for name, t in T.REACTION_TEMPLATES.items():
        r = T.calc_reaction_heat([(x["coeff"], x["smiles"], None) for x in t["reactants"]],
                                 [(x["coeff"], x["smiles"], None) for x in t["products"]])
        assert r.success, name


def test_screen():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.sidebar.selectbox[0].set_value(AMIDATION).run()
    next(b for b in at.button if b.label == "テンプレートを適用").click().run()
    next(b for b in at.button if b.label == "反応熱を計算").click().run()
    assert not at.exception and any("発熱反応" in m.value and "ΔH_rxn = -5" in m.value for m in at.markdown)
    # 生成物を文献値のないアニリドに変えると、安全評価の前に注意が出る
    at.text_input(key="thr1_smiles_0").set_value("CCOc1ccc(N)cc1")
    at.text_input(key="thp1_smiles_0").set_value("CCOc1ccc(NC(C)=O)cc1").run()
    next(b for b in at.button if b.label == "反応熱を計算").click().run()
    assert not at.exception
    text = " ".join(w.value for w in at.warning)
    assert "判定できません" in text and "N-アリールアミド" in text
    next(r for r in at.radio if "Cp × 質量から計算" in r.options).set_value("Cp × 質量から計算").run()
    assert not at.exception and any("不確かさを発熱側に見込むと" in c.value for c in at.caption)


def test_deleting_a_row_keeps_the_others():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.sidebar.selectbox[0].set_value(AMIDATION).run()
    next(b for b in at.button if b.label == "テンプレートを適用").click().run()
    keys = {t.key for t in at.text_input}
    at.button(key="thr1_del_0").click().run()
    left = [t.value for t in at.text_input if t.key.startswith("thr")]
    assert left == ["CC(=O)OC(C)=O"], left
    # 行を入れ替えたら key も変わる (同じ key だと、ブラウザに残った古い入力で上書きされる)
    assert not keys & {t.key for t in at.text_input}


def test_stoessel_classes():
    def cls(tp, mtsr, mtt, td24):
        return T.assess_process_safety(tp, mtsr - tp, mtt, td24)
    # Tp = 80 ℃。6 通りの並びと、値が等しい場合 (危険側に入る)
    for mtsr, mtt, td24, want in [(100, 120, 150, 1), (100, 150, 120, 2), (120, 100, 150, 3), (150, 100, 120, 4),
                                  (120, 150, 100, 5), (150, 120, 100, 5), (100, 100, 150, 1), (100, 120, 120, 2),
                                  (150, 100, 150, 4), (120, 150, 120, 5), (150, 100, 100, 5)]:
        assert cls(80, mtsr, mtt, td24).stoessel_class == want, (mtsr, mtt, td24)
    assert cls(80, 90, 70, 75).stoessel_class == 5       # TD24 ≤ Tp
    # TD24 が未入力なら、安全とは断定しない
    for mtsr, want in [(100, 1), (150, 3)]:
        r = cls(80, mtsr, 120, None)
        assert r.stoessel_class == want and "暫定" in r.stoessel_label and "リスク" not in r.stoessel_label


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"OK {name}")
