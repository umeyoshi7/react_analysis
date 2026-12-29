"""Psi4 なしで動く単体テスト (計算エンジンは偽物に差し替える).

    cd dft && python tests/test_rxn_qc.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import yaml

DFT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(DFT), str(DFT / "colab"), str(DFT.parent / "scripts")]

from hf_dft.units import HARTREE_TO_KJ  # noqa: E402
from rxn_qc import engine, job, runner, thermo  # noqa: E402

BASE = {"levels": ["a/x", "b/x"], "reactions": [
    {"id": "r", "reactants": ["C=C", "[H][H]"], "products": ["CC"], "dH_ref_kJ_mol": -136.5}]}


def _raises(fn, text: str) -> None:
    try:
        fn()
    except ValueError as e:
        assert text in str(e), e
        return
    raise AssertionError(f"エラーになるはずでした: {text}")


def _write(tmp, raw) -> str:
    p = Path(tmp, "job.yaml")
    p.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return str(p)


def _state(smiles: str, energies: dict, **kw) -> dict:
    return {"smiles": smiles, "symbols": ["X", "X", "X"], "coords": [[0, 0, 0]] * 3, "freqs_cm": [], "linear": False,
            "n_imag": 0, "energies": energies, **kw}


def test_thermo_water():
    # 水の実測の基本振動数から、H(298)−H(0) = 9.90 kJ/mol と Cp = 33.6 J/mol/K を再現する
    f = [3657.0, 1595.0, 3756.0]
    zpe = 0.5 * sum(f) * 0.01196266
    assert abs(thermo.h_corr_kJ(f, 3, False, 1.0, 298.15) - zpe - 9.90) < 0.05
    assert abs(thermo.cp_J(f, 3, False, 1.0, 298.15) - 33.59) < 0.15
    # 直線分子 N2: H(298)−H(0) = 8.67、単原子: 5/2 RT = 6.197
    assert abs(thermo.h_corr_kJ([2330.0], 2, True, 1.0, 298.15) - 0.5 * 2330 * 0.01196266 - 8.67) < 0.02
    assert abs(thermo.h_corr_kJ([], 1, False, 1.0, 298.15) - 6.197) < 0.01


def test_input_checks():
    r = {"id": "x", "reactants": ["C=C"], "products": ["CC"]}
    _raises(lambda: job.parse({"reactions": [r]}), "原子数が合いません")
    _raises(lambda: job.parse({"reactions": [{**r, "reactants": ["CC[NH3+].[Cl-]"]}]}), "フリー体")
    _raises(lambda: job.parse({"reactions": [{**r, "reactants": ["C=Q"]}]}), "無効な SMILES")
    _raises(lambda: job.parse({"reactions": [{**BASE["reactions"][0], "check": True}]}), "check_level")
    _raises(lambda: job.parse({"reactions": BASE["reactions"] * 2}), "重複")
    o2 = {"id": "o", "reactants": ["OO"], "products": ["O", {"smiles": "O=O", "coeff": 0.5}]}
    _raises(lambda: job.parse({"check_level": "c/x", "reactions": [{**o2, "check": True}]}), "開殻")
    j = job.parse({"reactions": [o2]})
    assert "[O][O]" in j.species() and job.multiplicity("[O][O]") == 3 and job.multiplicity("CC") == 1


def test_key_depends_on_settings_not_levels():
    j1, j2 = job.parse(BASE), job.parse({**BASE, "levels": ["c/x"]})
    j3 = job.parse({**BASE, "settings": {"n_keep": 5}})
    assert j1.key("CC") == j2.key("CC") != j3.key("CC")


def test_combine_and_derive():
    raw = {**BASE, "reactions": [{"id": "r", "products": [{"smiles": "CC", "name": "エタン"}],
           "reactants": [{"smiles": "C=C", "hf_kJ_mol": 52.4, "uncertainty_kJ": 0.5},
                         {"smiles": "[H][H]", "hf_kJ_mol": 0, "uncertainty_kJ": 0}], "dH_ref_kJ_mol": -136.5}]}
    j = job.parse(raw)
    e = lambda kj: kj / HARTREE_TO_KJ  # noqa: E731
    states = {"C=C": _state("C=C", {"a/x": 0, "b/x": 0}), "[H][H]": _state("[H][H]", {"a/x": 0, "b/x": 0}),
              "CC": _state("CC", {"a/x": e(-130), "b/x": e(-150)})}
    corr = -thermo.h_corr_kJ([], 3, False, 1, 298.15)      # 分子が 2 → 1 個に減る分
    from rxn_qc.reaction import combine
    r = combine(j.reactions[0], j, states)
    assert abs(r["dH298_kJ_mol"] - (-140 + corr)) < 1e-6 and abs(r["spread_kJ"] - 20) < 1e-6
    assert abs(r["uncertainty_kJ"] - 325 ** 0.5) < 1e-6
    assert any("check: true" in w for w in r["warnings"])
    assert abs(r["app_input"]["hf_kJ_mol"] - (52.4 - 140 + corr)) < 0.06 and r["app_input"]["smiles"] == "CC"
    states["CC"]["n_imag"] = 1
    assert any("虚振動が残って" in w for w in combine(j.reactions[0], j, states)["warnings"])


def test_derive_with_coefficient():
    # 無水酢酸 + 水 → 2 酢酸。未知が係数 2 の側にあるときも 1 分子あたりの値にする
    j = job.parse({"levels": ["a/x"], "reactions": [{
        "id": "h", "reactants": [{"smiles": "CC(=O)OC(C)=O", "hf_kJ_mol": -573.5, "uncertainty_kJ": 4},
                                 {"smiles": "O", "hf_kJ_mol": -241.8, "uncertainty_kJ": 0}],
        "products": [{"smiles": "CC(=O)O", "coeff": 2}]}]})
    from rxn_qc.reaction import derive_hf
    a = derive_hf(j.reactions[0], -50.7, 3.0, j)
    assert abs(a["hf_kJ_mol"] - (-433.0)) < 0.06 and abs(a["uncertainty_kJ"] - 2.5) < 1e-6


class FakeEngine:
    def __init__(self, fail_at: str | None = None):
        self.fail_at, self.calls = fail_at, []

    def _call(self, name):
        self.calls.append(name)
        if name == self.fail_at:
            raise RuntimeError("中断")

    def pick_conformer(self, smiles, mult):
        self._call("conf")
        return ["H", "H"], [[0, 0, 0], [0, 0, 0.74]], 1

    def minimum(self, symbols, coords, mult, log):
        self._call("freq")
        return {"coords": coords, "freqs_cm": [4400.0], "n_imag": 0, "n_retry": 0}

    def optimize(self, symbols, coords, mult):
        self._call("opt")
        return coords

    def energy(self, level, symbols, coords, mult):
        self._call(level)
        return -1.17


def test_resume_inside_molecule():
    saved: dict = {}

    def save(s):
        copy = json.loads(json.dumps(s))
        saved.clear()
        saved.update(copy)

    try:
        engine.compute("[H][H]", ["a/x", "b/x"], FakeEngine("b/x"), {}, save, log=lambda *_: None)
    except RuntimeError:
        pass
    again = FakeEngine()
    out = engine.compute("[H][H]", ["a/x", "b/x"], again, saved, save, log=lambda *_: None)
    assert again.calls == ["b/x"] and out["linear"] and set(out["energies"]) == {"a/x", "b/x"}


def test_run_skips_done_and_reports_failure():
    with tempfile.TemporaryDirectory() as tmp:
        path, out = _write(tmp, {**BASE, "job_name": "t"}), str(Path(tmp, "out"))
        j = job.load(path)
        ran: list[str] = []

        def spawn(smiles, fail=("CC",)):
            ran.append(smiles)
            if smiles in fail:
                return "わざと失敗"
            p = Path(out, "species", j.key(smiles) + ".json")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(_state(smiles, {"a/x": -1.0, "b/x": -1.0})), encoding="utf-8")
            return None

        first = runner.run(path, out, spawn, log=lambda *_: None)
        assert set(ran) == {"CC", "C=C", "[H][H]"} and "わざと失敗" in first["results"][0]["error"]
        ran.clear()
        second = runner.run(path, out, lambda s: spawn(s, ()), log=lambda *_: None)
        assert ran == ["CC"] and "dH298_kJ_mol" in second["results"][0]
        header, row = Path(out, "results.csv").read_text(encoding="utf-8").splitlines()
        assert header.count(",") == row.count(",")


def test_job_files():
    for name in ("rxn_example", "rxn_validation"):
        j = job.load(str(DFT / f"jobs/{name}.yaml"))
        assert job.estimate(j, "n2-highcpu-32") and job.estimate(j, "colab")
    assert len(j.reactions) == 20 and all(r.dH_ref_kJ_mol is not None for r in j.reactions)
    job.load(str(DFT / "tests/smoke.yaml"))


def test_import_to_app_table():
    import import_hf_qc as imp
    a = {"smiles": "CC(=O)Nc1ccccc1", "name": "X", "hf_kJ_mol": -126.04, "uncertainty_kJ": 11.0, "note": "n"}
    rows, skipped = imp.rows_from({"job_name": "t", "results": [
        {"id": "ok", "warnings": [], "app_input": a}, {"id": "bad", "error": "x"},
        {"id": "imag", "warnings": ["X: 虚振動が残っています。"], "app_input": a},
        {"id": "wide", "warnings": [], "app_input": {**a, "uncertainty_kJ": 50.0}}]})
    assert [r["hf_kJ_mol"] for r in rows] == [-126.0] and len(skipped) == 3
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp, "r.json"), Path(tmp, "hf_qc.csv")
        for value in (-126.0, -130.0):         # 2 回目は置き換え
            src.write_text(json.dumps({"results": [{"id": "ok", "app_input": {**a, "hf_kJ_mol": value}}]}), encoding="utf-8")
            assert imp.main([str(src), "--out", str(out)]) == 0
        table = imp.merge(out, [])
        assert len(table) == 1 and next(iter(table.values()))["hf_kJ_mol"] == "-130.0"


def test_notebook_is_up_to_date():
    import build_notebook as b
    assert b.OUT.read_text(encoding="utf-8") == b.build(), "python dft/colab/build_notebook.py を再実行してください"


def test_weak_spots():
    from rxn_qc.reaction import _weak_spots

    def spots(left, right):
        c = lambda xs: [{"smiles": s, "coeff": n} for s, n in xs]
        r = job.parse({"job_name": "t", "levels": ["b3lyp-d3bj/def2-tzvp"],
                   "reactions": [{"id": "x", "reactants": c(left), "products": c(right)}]}).reactions[0]
        return [(n, u) for n, u, _ in _weak_spots(r)]
    ph = "O=[N+]([O-])c1ccccc1"
    assert spots([(ph, 1), ("[H][H]", 3)], [("Nc1ccccc1", 1), ("O", 2)]) == [("ニトロ基", 45.0)]
    assert spots([("CC#N", 1), ("O", 1)], [("CC(N)=O", 1)]) == [("ニトリル", 30.0)]
    # 硝酸のニトロ基が生成物に移るだけなら、数は変わらない
    assert spots([("c1ccccc1", 1), ("O=[N+]([O-])O", 1)], [(ph, 1), ("O", 1)]) == []


def test_vertex_dry_run(capsys=None):
    import contextlib
    import io

    import submit_vertex as sv
    argv, buf = sys.argv, io.StringIO()
    common = ["--project", "p", "--bucket", "gs://b/x", "--image", "img", "--dry-run"]
    try:
        with contextlib.redirect_stdout(buf):
            sys.argv = ["x", "reaction", str(DFT / "jobs/rxn_example.yaml"), *common, "--resume", "gs://b/x/apap/20260101-000000/"]
            assert sv.main() == 0
            sys.argv = ["x", "run", str(DFT / "jobs/example.yaml"), *common]
            assert sv.main() == 0
    finally:
        sys.argv = argv
    text = buf.getvalue()
    assert "gs://b/x/apap/20260101-000000/out" in text and "n2-highcpu-32" in text and "n2-highmem-32" in text
    assert "指定なし" in text


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"OK {name}")
