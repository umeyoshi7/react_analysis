"""rxn_qc_colab.ipynb を生成する.

ノートブックだけを Colab に渡せば動くように、rxn_qc と必要な hf_dft のファイルをセルに埋め込む。
dft/rxn_qc/ などを直したら必ず再実行する (tests/test_rxn_qc.py が古いままだと失敗する)。

    python dft/colab/build_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

DFT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "rxn_qc_colab.ipynb"
SOURCES = [
    "environment.psi4.yml",
    "hf_dft/__init__.py", "hf_dft/units.py", "hf_dft/storage.py", "hf_dft/conformers.py",
    "rxn_qc/__init__.py", "rxn_qc/thermo.py", "rxn_qc/job.py", "rxn_qc/engine.py", "rxn_qc/reaction.py",
    "rxn_qc/runner.py", "rxn_qc/__main__.py",
]

INTRO = """# 反応熱の計算 (Psi4) — Google Colab 用

SMILES で書いた反応の気相の反応熱 ΔH(298 K) を、Psi4 で計算します。Vertex AI のジョブと同じプログラムです。

**使い方**
1. 「1. 設定」で保存先を選ぶ
2. 「4. 反応を書く」を自分の反応に書き換える
3. メニューの「ランタイム → すべてのセルを実行」

**知っておくこと**
- GPU は使いません。ランタイムのタイプは CPU のままで構いません (High-RAM が選べるなら、その方が大きい分子に向きます)。
- Colab は一定時間で切断されます。保存先を Google Drive にしておけば、もう一度すべてのセルを実行すると**計算済みの分子を飛ばして続きから**計算します。
- 大きい分子や多数の反応は、Vertex AI のジョブ (`dft/README.md`) を使ってください。
- 結果は気相の値です。溶媒中・液相・固相の反応熱には、蒸発熱や溶解熱を別に加えます。
"""

SETTINGS = """#@title 1. 設定 { display-mode: "form" }
#@markdown 結果を Google Drive に保存する (切断されても続きから再開できる)
USE_DRIVE = True  #@param {type:"boolean"}
#@markdown 保存先のフォルダ名 (Drive のマイドライブの下)
DRIVE_FOLDER = "rxn_qc"  #@param {type:"string"}

import os
from pathlib import Path

try:
    from google.colab import drive
    IN_COLAB = True
except ImportError:            # Colab 以外の Jupyter
    IN_COLAB = False

WORK = Path("/content/rxn_qc_app") if IN_COLAB else Path.cwd() / "rxn_qc_app"
if IN_COLAB and USE_DRIVE:
    drive.mount("/content/drive")
    RESULTS = Path("/content/drive/MyDrive") / DRIVE_FOLDER
else:
    RESULTS = WORK / "results"
for d in (WORK / "hf_dft", WORK / "rxn_qc", RESULTS):
    d.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
print("結果の保存先:", RESULTS)
"""

INSTALL = """#@title 3. Psi4 を入れる (約 2〜4 分。2 回目以降は飛ばす)
import subprocess
MM = f"{WORK}/bin/micromamba"
ENV = f"{WORK}/mm"
if not Path(ENV, "envs/rxnqc/bin/psi4").exists():
    !curl -sL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C {WORK} bin/micromamba
    !{MM} create -y -q -r {ENV} -f environment.psi4.yml > install.log 2>&1 || tail -20 install.log
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"
RUN = f"{MM} run -r {ENV} -n rxnqc python -m rxn_qc"
!{MM} run -r {ENV} -n rxnqc python -c "import psi4, rdkit; print('Psi4', psi4.__version__, '/ RDKit', rdkit.__version__)" 2>/dev/null
"""

ESTIMATE = """#@title 5. 入力の検査と所要時間の目安
# 原子数の合わない反応や無効な SMILES は、ここでエラーになる
import yaml
JOB_NAME = yaml.safe_load(open("job.yaml", encoding="utf-8")).get("job_name", "rxn-qc")
OUT = RESULTS / JOB_NAME
!{RUN} estimate job.yaml --machine colab 2>/dev/null || {RUN} estimate job.yaml --machine colab
"""

RUN_CELL = """#@title 6. 計算する (切断されたら、すべてのセルをもう一度実行すれば続きから)
!cp job.yaml "{OUT}.yaml"
!{RUN} run job.yaml --out "{OUT}" 2>/dev/null
"""

SHOW = """#@title 7. 結果の表
import json
import pandas as pd
payload = json.load(open(OUT / "results.json", encoding="utf-8"))
rows = []
for r in payload["results"]:
    if "error" in r:
        rows.append({"反応": r["name"], "注意": r["error"]})
        continue
    rows.append({"反応": r["name"], "ΔH(298 K) kJ/mol": round(r["dH298_kJ_mol"], 1), "±": round(r["uncertainty_kJ"], 1),
                 **{lv: round(v, 1) for lv, v in r["dH298_by_level"].items()},
                 "文献": r.get("dH_ref_kJ_mol"), "注意": " / ".join(r["warnings"])})
    if "app_input" in r:
        a = r["app_input"]
        print(f"アプリの手動入力用: {a['name']} ({a['smiles']}) ΔHf° = {a['hf_kJ_mol']} ± {a['uncertainty_kJ']} kJ/mol / {a['note']}")
pd.DataFrame(rows).dropna(axis=1, how="all")
"""

DOWNLOAD = """#@title 8. results.json をダウンロードする
# アプリに登録するには、手元で次を実行する:  python scripts/import_hf_qc.py results.json
if IN_COLAB:
    from google.colab import files
    files.download(str(OUT / "results.json"))
else:
    print(OUT / "results.json")
"""


def _cell(kind: str, text: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def _writefile(path: str, text: str) -> dict:
    return _cell("code", f"%%writefile {path}\n{text}")


def build() -> str:
    cells = [_cell("markdown", INTRO), _cell("code", SETTINGS),
             _cell("markdown", "## 2. プログラムを書き出す\n`dft/` の内容をそのまま埋め込んだものです。編集は不要です。")]
    cells += [_writefile(p, (DFT / p).read_text(encoding="utf-8")) for p in SOURCES]
    cells += [
        _cell("code", INSTALL),
        _cell("markdown", "## 4. 反応を書く\n"
              "- 反応の前後で原子数を合わせます。係数は `coeff: 2` のように書きます (省略時は 1)。\n"
              "- 塩や溶媒和物は、フリー体の SMILES を使います。\n"
              "- 値がわかっている化合物に `hf_kJ_mol` を書き、**1 つだけ空けておく**と、その化合物の ΔHf° も逆算します。\n"
              "- 別の反応を計算するときは `job_name` も変えます (結果のフォルダ名になります)。"),
        _writefile("job.yaml", (DFT / "jobs/rxn_example.yaml").read_text(encoding="utf-8")
                   .replace("  workers: 2  ", "  workers: 1  ")),
        _cell("code", ESTIMATE), _cell("code", RUN_CELL), _cell("code", SHOW), _cell("code", DOWNLOAD),
    ]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"colab": {"provenance": []}, "language_info": {"name": "python"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}}}
    return json.dumps(nb, ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    OUT.write_text(build(), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
