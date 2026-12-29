# react_analysis

SMILES を入力すると反応スキームを描き、反応熱 ΔH_rxn を推算する Streamlit アプリです。推算した反応熱から、暴走反応の
リスク (MTSR / TD24 / Stoessel) も評価します。文献値がなく、基団寄与法も外れやすい化合物は、量子化学計算で値を補います。

**量子化学計算はアプリの中では動きません。** Vertex AI か Google Colab で計算し、結果の表だけをアプリに取り込みます。

```
[計算] dft/ (Vertex AI / Colab / Linux)          [アプリ] Streamlit (ローカル / Cloud Run)
  rxn_qc : 反応熱 (Psi4)        ─┐
                                 ├ results.json → scripts/import_hf_qc.py → data/hf_qc.csv → app.py
  hf_dft : 化合物の ΔHf° (PySCF) ─┘
```

- [1. 量子化学計算の手法](#1-量子化学計算の手法)
- [2. 量子化学計算を使う機能](#2-量子化学計算を使う機能)
- [3. 運用方法](#3-運用方法)
- [4. アプリの計算仕様](#4-アプリの計算仕様)
- [5. ファイル構成](#5-ファイル構成)
- [6. 既知の制限と未確認事項](#6-既知の制限と未確認事項)

# 1. 量子化学計算の手法

## 1-1. 使い分け

| | `rxn_qc` (迷ったらこちら) | `hf_dft` |
|---|---|---|
| 求めるもの | 反応熱 ΔH_rxn。未知の ΔHf° を 1 つ逆算できる | 化合物ごとの ΔHf° |
| プログラム | Psi4 | PySCF + xTB |
| 考え方 | 反応の前後のエネルギー差。似た結合の誤差が打ち消し合う | 既知の分子で校正し、元素・結合ごとの誤差を補正する |
| 事前の校正 | 不要 | 必要 (計算レベルごとに 1 回) |
| 塩・溶媒和物 | 扱わない | 扱う (会合エンタルピーも出る) |
| 実行場所 | Vertex AI / Colab / Linux・WSL | Vertex AI / Linux・WSL |
| 精度 | 検証 18 反応で平均誤差 11.0 kJ/mol | 校正 79 分子の 1 点抜き検証で RMSE 9.9 kJ/mol |

どちらも出るのは**気相 298.15 K** の値です。

## 1-2. rxn_qc の手順 (既定の設定)

| 段階 | 手法 | 目的 |
|---|---|---|
| 1. 配座 | RDKit で 30 個作り、3 個を B3LYP-D3(BJ)/def2-SVP で比較 | 安定な形を選ぶ |
| 2. 振動数 | HF/def2-SVP で最適化して計算 (倍率 0.90) | 熱補正、ゼロ点振動、Cp。安定構造かどうかの確認 |
| 3. 構造最適化 | B3LYP-D3(BJ)/def2-SVP | エネルギー計算に使う構造 |
| 4. エネルギー | B3LYP-D3(BJ) と ωB97X-D の 2 種、def2-TZVP | 平均を採用し、差を不確かさに含める |
| 5. 検算 (任意) | DLPNO-CCSD(T) など。`check_level` で指定 | `check: true` の反応で、この値を採用する |

- 不確かさは √(15² + (2 種の差/2)²) kJ/mol です。検算した反応は ±6 kJ/mol としますが、この値は目安で、検証していません。
- ニトロ基・ニトリルの数が変わる反応は、不確かさを 45・30 kJ/mol 以上に広げて警告します。
- 虚振動が残ると、構造を崩して自動でやり直します (最大 3 回)。
- 酸素などの開殻分子を含む反応には、`check: true` を使えません。

## 1-3. hf_dft の手順

RDKit で配座探索 → GFN2-xTB で構造最適化と振動解析 → B3LYP-D3(BJ)/def2-SVP でエネルギー → 元素・結合の補正

塩の固体の値には、固体 → 気相イオン対のエンタルピー (実測値など) が別に必要です。

## 1-4. rxn_qc の検証結果 (2026-12-29)

| 項目 | 結果 |
|---|---|
| 平均誤差 | **11.0 kJ/mol** (中央値 7.6)。目標の 10 kJ/mol 以内に**未達** |
| 発熱・吸熱の取り違え | 0 件 / 18 反応 |
| ニトロベンゼンの還元 | 発熱を 42 kJ/mol **小さく**見積もる |
| アセトニトリルの水和 | 発熱を 28 kJ/mol 大きく見積もる |

**ニトロ還元の安全評価に、この計算値だけを使わないでください。** 外れの原因が計算と文献値のどちらにあるかは未確認です。
検証用 20 反応のうち、アセトアミノフェンとアセトアニリドの合成は未計算です。反応ごとの表は [`dft/README.md`](dft/README.md) にあります。

# 2. 量子化学計算を使う機能

| アプリの機能 | 量子化学の使われ方 |
|---|---|
| ΔHf° の取得 | `data/hf_qc.csv` の値を、文献値の次、基団寄与法の前に使う (画面の手法名は「量子化学」) |
| 反応熱 ΔH_rxn と不確かさ | 上の ΔHf° と、化合物ごとの不確かさを使う |
| エネルギー図、温度補正後の ΔH | 反応熱を通じて反映される |
| 安全評価 (ΔTad、MTSR、Stoessel) | 反応熱から ΔTad を計算する場合に反映される |
| ΔHf° の手動入力 | 結果の `app_input` (値、不確かさ、出典メモ) をそのまま入力できる |

次の機能には**使われません**。

- Cp (温度補正): `rxn_qc` は ΔCp も出力するが、アプリは文献値・Joback 法・概算式を使う
- 溶媒補正 (手動入力)、液相補正 (蒸発熱)
- TD24 (分解反応の速度は計算していない)

現在の `data/hf_qc.csv` は見出し行だけです。**計算結果を取り込むまで、アプリは量子化学の値を使いません。**

# 3. 運用方法

## 3-1. 普段の流れ

1. アプリで反応を入力する。
2. 警告を見る。すべて文献値で警告がなければ、そのまま使える。
3. 「外れやすい構造」や「発熱か吸熱かを判定できません」と出たら、文献値を探して手動入力する。
4. 文献値がなければ、`rxn_qc` で計算して取り込む (3-3、3-4)。
5. 安全性の最終判断は、反応熱量計 (RC1) や DSC の実測で行う。

## 3-2. アプリの起動とデプロイ

```bash
pip install -r requirements.txt
streamlit run app.py
```

```bash
docker build -t react-analysis .
docker run -p 8080:8080 react-analysis
```

Cloud Run (asia-northeast1)、ポート 8080 を想定しています。イメージに入るのは `app.py`、`src/`、`data/` だけです。
`data/` を更新したら、イメージを作り直してデプロイするまで本番には反映されません。

## 3-3. 量子化学計算を実行する

入力は YAML です。[`dft/jobs/rxn_example.yaml`](dft/jobs/rxn_example.yaml) を写して書き換えます。アプリに取り込むには、
**ΔHf° を知りたい化合物 1 つだけ `hf_kJ_mol` を空け、ほかの化合物には文献値を入れます。**

```yaml
reactions:
  - id: apap
    reactants:
      - {smiles: "Nc1ccc(O)cc1", name: 4-アミノフェノール, hf_kJ_mol: -86.0, uncertainty_kJ: 5.0}
      - {smiles: "CC(=O)OC(C)=O", name: 無水酢酸, hf_kJ_mol: -573.5, uncertainty_kJ: 4.0}
    products:
      - {smiles: "CC(=O)Nc1ccc(O)cc1", name: アセトアミノフェン}      # ここを逆算する
      - {smiles: "CC(=O)O", name: 酢酸, hf_kJ_mol: -432.2, uncertainty_kJ: 1.0}
```

**Google Colab** (少数の小さい分子向け): [`dft/colab/rxn_qc_colab.ipynb`](dft/colab/rxn_qc_colab.ipynb) を Colab に
アップロードし、「4. 反応を書く」のセルを書き換えて、すべてのセルを実行します。結果は Google Drive に保存されます。

**Vertex AI** (大きい分子、多数の反応向け): リポジトリの直下で実行します。

```bash
# イメージの作成 (初回と、dft/ のコードを変えたとき)
gcloud builds submit dft --config dft/cloudbuild.psi4.yaml \
  --substitutions _IMAGE=asia-northeast1-docker.pkg.dev/<PROJECT>/hf-dft/rxn-qc:latest

# 投入。まず --dry-run で入力の検査と見積もりだけを行い、問題なければ外して投入する
python dft/submit_vertex.py reaction dft/jobs/rxn_example.yaml \
  --project <PROJECT> --bucket gs://<BUCKET>/rxn-qc \
  --image asia-northeast1-docker.pkg.dev/<PROJECT>/hf-dft/rxn-qc:latest --spot --dry-run
```

- 実行時間の上限は付けていません。ただし Vertex AI の既定で 7 日を超えると止まります。
- 計算は分子ごとに保存します。途中で止まったら、Colab はもう一度実行、Vertex AI は `--resume gs://<BUCKET>/rxn-qc/<job_name>/<日時>`
  を付けて投入し直すと、続きから計算します。

Linux / WSL での実行、`hf_dft` の使い方、出力の一覧は [`dft/README.md`](dft/README.md) を見てください。

## 3-4. 結果をアプリに取り込む

```bash
python scripts/import_hf_qc.py results.json --dry-run   # 内容の確認だけ
python scripts/import_hf_qc.py results.json             # data/hf_qc.csv に書き込む
```

- 取り込むのは `app_input` のある結果だけです。`hf_kJ_mol` を空けた化合物が 1 つでない反応は対象外です。
- 虚振動が残った結果と、不確かさが ±30 kJ/mol を超える結果は、自動で除外します。
- 取り込む前に、`results.json` の `warnings` を確認してください。
- 同じ化合物は新しい値で上書きします。文献値がある化合物では、文献値が優先されます。

## 3-5. 保守

| 変えたもの | 行うこと |
|---|---|
| 文献値を追加・修正する | `data/hf_gas.csv` は直接編集せず、`scripts/build_hf_db.py` の `ROWS` を直して再実行する (InChIKey を付けるため) |
| `dft/rxn_qc/`、`environment.psi4.yml`、`rxn_example.yaml` など | `python dft/colab/build_notebook.py` でノートブックを作り直し、Vertex AI のイメージも作り直す |
| `rxn_qc` の計算条件 | `dft/jobs/rxn_validation.yaml` (20 反応、文献値付き) を流し、誤差を確かめる |
| `hf_dft` の計算レベル | 校正ジョブをやり直す |
| 基団寄与法の警告の基準 | `python scripts/benchmark_group_contribution.py` で誤差を再計算する (`chemicals` が必要) |
| ライブラリの更新 | `pulp` は 3.3.0 のままにする。4.x では基団分割の多くが失敗する |

コードを変えたらテストを実行します。Psi4 と PySCF は不要です。

```bash
python tests/test_app.py
python dft/tests/test_rxn_qc.py    # pyyaml が必要
python dft/tests/test_hf_dft.py    # pyyaml が必要
```

Windows で文字化けやエンコードのエラーが出る場合は、環境変数 `PYTHONUTF8=1` を設定してください。

# 4. アプリの計算仕様

## 4-1. 機能

| 機能 | 内容 |
|---|---|
| 反応スキーム | SMILES から RDKit で 2D 構造式を描き、反応物 → 生成物を表示 |
| 反応熱 | 4-2 の順に ΔHf° を取得して計算し、不確かさも表示 |
| 反応テンプレート | 付加、置換、脱離、縮合、アミド化、環化、燃焼など 9 種類 |
| 温度補正 | Kirchhoff 則 ΔH(T) ≈ ΔH°(298 K) + ΔCp(T − 298.15) |
| 溶媒補正 | 溶媒の選択 (誘電率の表示) と、補正値の手動入力 |
| エネルギー図 | エンタルピーレベル図 (Plotly) |
| プロセス安全評価 | MTSR と TD24 の計算、Stoessel の 5 段階のクラス分け |

Stoessel のクラスは、温度の並びで決めます (等しい場合は危険側)。TD24 が未入力なら分解の有無を判断できないため、「暫定」と表示します。

| クラス | 条件 |
|---|---|
| 1 | MTSR ≤ MTT < TD24 |
| 2 | MTSR < TD24 ≤ MTT |
| 3 | MTT < MTSR < TD24 |
| 4 | MTT < TD24 ≤ MTSR |
| 5 | TD24 ≤ MTSR かつ TD24 ≤ MTT、または TD24 ≤ Tp |

## 4-2. ΔHf° の取得順序

最初に値が得られた手法を使います (`src/thermochemistry.py` の `get_hf()`)。

| 順 | 手法 | 不確かさ (kJ/mol) |
|---|---|---|
| 1 | 手動入力 | 画面で指定 (既定 ±10) |
| 2 | 組込みの文献値表 | 1 |
| 3 | `data/hf_gas.csv` (文献値) | 化合物ごと |
| 4 | `data/hf_qc.csv` (量子化学) | 化合物ごと |
| 5 | Gani 基団寄与法 | 10。外れやすい構造では 20〜400 |
| 6 | Joback 基団寄与法 | 25。外れやすい構造では 25〜460 |

- 反応熱の不確かさは、各化合物の「不確かさ × 係数」の二乗和平方根です。
- 外れやすい構造 (N-アリールアミド、ニトロ基、3・4 員環、多ハロゲンなど 15 種) では、不確かさを広げます。±25 を超えると警告します。
  基準は、実測値のある 710 化合物との比較です。N-アリールアミドだけは 2 例から決めました (60〜90 kJ/mol 高く出る)。
- 不確かさの範囲に 0 を含む反応熱と、基団寄与法を使った反応熱には、安全評価の画面で注意を出します。
- 文献値と推算値が混ざる場合も警告します。
- 立体異性体だけが CSV と違う場合は、候補が 1 つのときに限って値を流用し、警告します。
- コードから手動値を渡すときは `ManualHf(value, uncertainty_kJ, note)` を使います。数値だけを渡すと不確かさ 0 として扱います。

## 4-3. 塩・溶媒和物・イオン

基団寄与法の対象は、中性の単一分子だけです。SMILES に `.` を含むか、正味の電荷がある場合は、表に値がなければ推算せず、
フリー体の SMILES か手動入力を案内します。反応熱にはフリー体の ΔHf° を使います。塩・溶媒和物そのものの値は `hf_dft` で求めます。

## 4-4. 液相補正

化合物ごとに気体か液体を選べます。液体では、気相の ΔHf° から 298.15 K の蒸発エンタルピーを引きます。

- 蒸発エンタルピーは、組込み表 → `data/hf_gas.csv` の `hvap_kJ_mol` 列 → Joback 法の値を Watson 式で 298 K に換算、の順で取得します。
  推算値の不確かさは max(4, 15%) kJ/mol です。
- 蒸発エンタルピーが得られない化合物 (常温で気体の物質など) は、手動入力が必要です。
- 手動入力した値は、選んだ相の値としてそのまま使います。
- 温度補正の Cp は気相のままなので、液相を含む場合は警告します。

## 4-5. Cp の取得

文献値表 → Joback 法 → 概算式 `Cp ≈ 19.6 + 6.27 × 原子数 (H を含む)` の順に使います。概算式の平均誤差は、独立なデータ
(Poling、344 化合物) に対して 11%、誤差の大きい上位 10% では約 30% です。概算式を使うと、温度補正に警告が付きます。

# 5. ファイル構成

```
app.py                     # Streamlit の画面
src/thermochemistry.py     # ΔHf° の取得、反応熱、Cp、温度補正、構造式の描画、安全評価
data/
  hf_gas.csv               # 文献値 ΔHf° (気体, 298.15 K)
  hf_qc.csv                # 量子化学の計算済み ΔHf° (同じ形式)
requirements.txt / Dockerfile / .dockerignore
scripts/
  build_hf_db.py           # hf_gas.csv を作る
  import_hf_qc.py          # 計算結果を hf_qc.csv に取り込む
  benchmark_group_contribution.py  # 基団寄与法を実測値と比べる
tests/test_app.py          # アプリのテスト
dft/                       # 量子化学計算 (アプリとは別に動く)
  README.md                # 詳しい使い方と検証結果
  rxn_qc/                  # 反応熱 (Psi4)
  hf_dft/                  # 化合物ごとの ΔHf° (PySCF)
  submit_vertex.py         # Vertex AI への投入 (reaction / run / calibrate)
  colab/                   # Colab ノートブックと、その生成スクリプト
  jobs/                    # 入力 YAML の例、検証用 20 反応
  environment.psi4.yml / Dockerfile.psi4 / cloudbuild.psi4.yaml   # rxn_qc の実行環境
  requirements.txt / Dockerfile                                   # hf_dft の実行環境
  reference_set.csv / build_reference_set.py                      # hf_dft の校正用分子
  tests/                   # 計算プログラムなしで動くテスト
docs/
  SLE_PLAN.md              # 拡張計画 (溶解度、多形、オイルアウトなど)
  psi4_book_summary.pptx   # Psi4 の要点、ほかの手法との比較、アプリの使い方 (画面つき)
```

# 6. 既知の制限と未確認事項

**制限**

- 相の補正は気体 → 液体だけです。固相は扱いません。
- 量子化学の値は気相の値です。溶媒中・液相の反応熱には、溶解熱や蒸発熱を別に考える必要があります。
- Cp の概算式は粗く、スルホニルクロリドなどの構造では精度が未確認です。必要なら `_CP_RAW` に文献値を追加します。
- アプリの画面では量子化学の精度を「約 ±10 kJ/mol」と表示していますが、検証後の基準は ±15 kJ/mol です (計算には影響しません)。

**未確認**

- Vertex AI への実際の投入と、`rxn_qc` のイメージの作成 (`--dry-run` まで確認)。
- Google Colab 本体での動作 (同じノートブックの旧版を、Linux 上で最後まで実行して確認)。
- DLPNO-CCSD(T) による検算の効果。
- アセトアミノフェンの文献値の論文本文 (doi:10.1007/s10973-009-0634-y) と、アセトアニリドの値 (固体の値と昇華熱からの推定)。
- `data/hf_gas.csv` で出典間の値が食い違った化合物は、不確かさを広げて出典列に記載しています。
