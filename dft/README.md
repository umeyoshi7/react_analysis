# dft/ — 量子化学による反応熱・標準生成エンタルピーの計算

| 知りたいもの | 使うもの | 実行場所 |
|---|---|---|
| **反応熱** ΔH_rxn (迷ったらこちら) | `rxn_qc` (Psi4)。校正は不要 | Vertex AI / Google Colab / Linux |
| 化合物単独の ΔHf°、塩・溶媒和物の会合エンタルピー | `hf_dft` (PySCF)。先に校正ジョブが必要 | Vertex AI / Linux |

どちらの結果も `python scripts/import_hf_qc.py results.json` でアプリ (`data/hf_qc.csv`) に取り込めます。

# 1. 反応熱 — rxn_qc (Psi4)

反応物と生成物を同じ計算レベルで計算し、その差から気相の ΔH(298 K) を求めます。似た結合が前後で打ち消し合うので、
化合物ごとの ΔHf° を経由するより誤差が小さくなります。

```
配座 (RDKit) → DFT で選別 → HF/def2-SVP で最適化・振動数 → B3LYP-D3(BJ)/def2-SVP で最適化
             → B3LYP-D3(BJ) と ωB97X-D の 2 種で def2-TZVP の一点計算 → ΔH(298 K)
```

- 値は 2 種の平均、不確かさは √(15² + (差/2)²) kJ/mol です。差が 10 kJ/mol を超えると検算を勧める注意が出ます。
  ニトロ基やニトリルの数が変わる反応は、DFT が大きく外れるため、不確かさを 30〜45 kJ/mol 以上に広げて警告します。
- `check: true` を付けた反応は `check_level` (例: `dlpno-ccsd(t)/cc-pvtz`) でも計算し、その値を採用します。
- 虚振動が残ったら、構造を崩して自動でやり直します (最大 3 回)。
- `hf_kJ_mol` を 1 化合物だけ空けておくと、その化合物の ΔHf° を逆算し、アプリの手動入力用に出力します。
- 出るのは**気相**の値です。溶媒中・液相・固相の値には、蒸発熱や溶解熱を別に加えます。塩やイオンは扱いません。

## 1-1. Google Colab で動かす

1. [`colab/rxn_qc_colab.ipynb`](colab/rxn_qc_colab.ipynb) を Colab にアップロードする (「ファイル → ノートブックをアップロード」)。
2. 「4. 反応を書く」のセルを書き換え、「すべてのセルを実行」する。

必要なコードはノートブックに埋め込んであり、リポジトリの取得は不要です。結果は Google Drive に保存され、切断されても
もう一度実行すれば続きから計算します。GPU は使いません。

`rxn_qc/`、`environment.psi4.yml`、`jobs/rxn_example.yaml` などを直したら、`python dft/colab/build_notebook.py` で作り直してください。

## 1-2. Vertex AI で動かす

```bash
# イメージ作成 (初回とコード変更時)
gcloud builds submit dft --config dft/cloudbuild.psi4.yaml \
  --substitutions _IMAGE=asia-northeast1-docker.pkg.dev/<PROJECT>/hf-dft/rxn-qc:latest

# 投入。先に --dry-run を付けると、入力の検査と見積もりだけを行う
python dft/submit_vertex.py reaction dft/jobs/rxn_example.yaml \
  --project <PROJECT> --bucket gs://<BUCKET>/rxn-qc \
  --image asia-northeast1-docker.pkg.dev/<PROJECT>/hf-dft/rxn-qc:latest --spot
```

- 既定のマシンは n2-highcpu-32 です。メモリ不足で止まる場合は `workers` を減らすか、`--machine-type n2-standard-32` を使います。
- 実行時間の上限は付けていません (`--timeout-hours` で付けられます)。ただし Vertex AI 側の既定で 7 日を超えると止まります。
  その場合は `--resume gs://<BUCKET>/rxn-qc/<job_name>/<日時>` を付けて投入し直すと、計算済みの分子を飛ばして続けます。

## 1-3. Linux / WSL で動かす

```bash
cd dft
micromamba create -y -f environment.psi4.yml
micromamba run -n rxnqc python -m rxn_qc run jobs/rxn_example.yaml --out out
```

## 1-4. 出力

| ファイル | 内容 |
|---|---|
| `results.json` | 反応熱、計算レベルごとの値、不確かさ、ΔCp、注意、逆算した ΔHf° (`app_input`) |
| `results.csv` | 一覧表 |
| `species/*.json` | 分子ごとの構造・振動数・エネルギー。再開と再利用に使う。計算レベルを足すと、足りない分だけ計算する |
| `structures/*.xyz` | 最適化した構造 |
| `logs/*.log` | 失敗した分子の Psi4 の出力 |

## 1-5. 検証

`jobs/rxn_validation.yaml` の 20 反応のうち、18 反応を WSL (4 スレッド) で計算しました。

| 項目 | 結果 |
|---|---|
| 平均誤差 | **11.0 kJ/mol** (中央値 7.6、二乗平均平方根 14.7)。目標の 10 kJ/mol 以内には**届いていない** |
| 符号の誤り | 0 件 |
| 最大の外れ | ニトロベンゼンの還元 +42 (発熱を小さく見積もる)、アセトニトリルの水和 −28 |

この結果に合わせて、不確かさの基準を ±10 から ±15 kJ/mol に広げ、ニトロ基・ニトリルの数が変わる反応には警告を付けました。
**汎関数 2 種の差が小さくても、正しいとは限りません** (スルフィドの酸化は差 2 kJ/mol に対し、誤差 16 kJ/mol)。
不確かさと警告は同じ 18 反応から決めたもので、別の反応では確かめていません。

| 反応 | 文献値 | 計算値 | 誤差 (kJ/mol) |
|---|---|---|---|
| ニトロベンゼンの還元 | −463.6 | −421.2 | +42.4 |
| アセトニトリルの水和 | −70.5 | −98.5 | −28.0 |
| スルフィドの酸化 | −220.2 | −204.2 | +16.0 |
| ベンゼンのニトロ化 | −123.3 | −108.2 | +15.1 |
| メタノールのカルボニル化 | −121.8 | −136.4 | −14.6 |
| プロペンの水和 | −50.8 | −61.8 | −11.0 |
| 塩化アセチルのアミド化 | −74.2 | −63.9 | +10.3 |
| アセトンの水素化 | −56.5 | −48.1 | +8.4 |
| エステル化 | −20.0 | −12.3 | +7.7 |
| エチレンの水素化 | −136.6 | −144.2 | −7.6 |
| エチレンへのHCl付加 | −72.5 | −79.2 | −6.7 |
| スチレンの水素化 | −118.0 | −124.0 | −6.0 |
| シクロプロパンの水素化分解 | −158.3 | −164.0 | −5.7 |
| エチレンオキシドの水和 | −95.0 | −100.5 | −5.5 |
| 無水酢酸の加水分解 | −50.7 | −56.0 | −5.3 |
| ベンゼンの塩素化 | −123.4 | −119.5 | +3.9 |
| メタンの塩素化 | −99.5 | −96.5 | +3.0 |
| Diels–Alder | −167.6 | −167.8 | −0.2 |

残りの 2 反応 (アセトアミノフェン、アセトアニリドの合成) は、手元の PC のメモリが足りず未計算です。クラウドで
`jobs/rxn_validation.yaml` を流すと、20 反応すべてを確かめられます。

外れた反応を DLPNO-CCSD(T)/cc-pVTZ で検算しようとしましたが、これもメモリ不足で終わっていません。そのため、外れの原因が
DFT にあるのか文献値にあるのかは未確認で、`check: true` で誤差が減ることも、この検証では確かめられていません。

# 2. 化合物ごとの ΔHf° — hf_dft (PySCF)

Streamlit アプリの外で動かす、Vertex AI 用のバッチ計算です。SMILES を書いた YAML を渡すと、
配座探索 → xTB 構造最適化 → xTB の振動解析 → DFT 一点計算 を行い、気相 ΔHf°(298 K) を出します。
結果は GCS に保存され、フリー体の値はアプリの「ΔHf° 手動入力」にそのまま貼れます。

## 何を計算するか

| 入力 | 出力 |
|------|------|
| 中性の単一分子 | 気相 ΔHf° |
| 溶媒和物・水和物（`.` 区切りで中性の成分） | 複合体の気相 ΔHf°、会合エンタルピー、フリー体の ΔHf° |
| 塩（電荷を持つ成分） | イオン対の気相 ΔHf°、フリー体（中和した分子）の ΔHf° |

アプリの反応熱計算で使うのは**フリー体**の値です（`app_input` にまとめて出力します）。
塩・溶媒和物そのものの値を反応に使いたい場合は、結果の `whole` を手動入力してください。

塩の固体の ΔHf° は、気相のイオン対の値から「固体 → 気相イオン対」のエンタルピーを引いて求めます。
この値は DFT の一点計算では出ないので、実測値か周期系の計算値を `sublimation_enthalpy_kJ_mol` で与えてください。
与えなければ気相の値のみを出力し、固体の値とは書きません。

## 手法

```
ΔHf°(298) = E_DFT + H_corr + Σ n_e·c_e + Σ m_b·d_b
```

- `E_DFT`: PySCF の DFT 一点計算（既定は B3LYP-D3(BJ)/def2-SVP、密度フィッティング）
- `H_corr`: xTB (GFN2) の構造・ヘッセ行列から、調和振動・剛体回転・理想気体近似で求めた H(298) − E
- `c_e`（元素）, `d_b`（結合タイプ）: ΔHf° が既知の小分子 `reference_set.csv` への最小二乗フィット（結合項のみリッジ正則化）。
  DFT の元素ごと・結合ごとの系統誤差を吸収する。フィットは `calibrate` ジョブで行い、結果を JSON に保存する。
- 不確かさ: 校正の leave-one-out RMSE を、参照分子より大きい分だけ √(重原子数比) で拡大した目安。

精度の限界:
- 参照分子は重原子 14 個以下です。それより大きい分子は外挿になり、表示される不確かさより実際の誤差が大きくなり得ます。
- 柔軟な大分子では、配座探索の不足が誤差の主因になります。配座ごとのエネルギー差は数十 kJ/mol あります。
- 反応熱を知りたいだけなら、反応中心を含む小さなモデル化合物の値で足りることが多く、その方が精度も費用も有利です。

## 使い方

### 1. 見積もり（ローカル、重い依存なしで動く）

```bash
cd dft
python -m hf_dft estimate jobs/example.yaml --machine n2-highmem-32
```

### 2. イメージのビルド

```bash
gcloud builds submit dft \
  --tag asia-northeast1-docker.pkg.dev/<PROJECT>/hf-dft/hf-dft:latest
```

### 3. 校正ジョブ（計算レベルごとに 1 回）

```bash
python dft/submit_vertex.py calibrate dft/jobs/calibrate.yaml \
  --project <PROJECT> --bucket gs://<BUCKET>/hf-dft \
  --image asia-northeast1-docker.pkg.dev/<PROJECT>/hf-dft/hf-dft:latest \
  --machine-type n2-standard-32 --spot
```

校正ファイルは `gs://<BUCKET>/hf-dft/calibration/calibration_<xc>_<basis>_<disp>.json` に出力されます。
出力される RMSE(LOO) と外れ値の一覧（`rejected`）を必ず確認してください。

### 4. 推算ジョブ

`jobs/example.yaml` の `calibration:` に上の JSON を指定して投入します。

```bash
python dft/submit_vertex.py run dft/jobs/example.yaml \
  --project <PROJECT> --bucket gs://<BUCKET>/hf-dft \
  --image asia-northeast1-docker.pkg.dev/<PROJECT>/hf-dft/hf-dft:latest \
  --machine-type n2-highmem-32 --spot
```

`--dry-run` を付けると、送信せずに投入内容と見積もりだけを表示します。

Spot VM が中断されると Vertex AI が自動で再実行します。`results.json` を化合物ごとに書き出しているので、
再実行では計算済みの化合物を飛ばします。

### 出力（`gs://<BUCKET>/hf-dft/<job_name>/<日時>/out/`）

| ファイル | 内容 |
|----------|------|
| `results.json` | 全結果。エネルギー、補正、不確かさ、警告、所要時間 |
| `results.csv` | 一覧表 |
| `structures/*.xyz` | xTB で最適化した構造 |

`results.json` の各化合物の `app_input` が、アプリの手動入力欄に入れる値です。

| キー | アプリの入力欄 |
|------|----------------|
| `smiles` | SMILES（フリー体） |
| `hf_kJ_mol` | ΔHf° 手動入力 |
| `uncertainty_kJ` | 不確かさ ± |
| `note` | 出典メモ |

## 入力 YAML

`jobs/example.yaml` を参照。主な項目:

| キー | 内容 |
|------|------|
| `level` | `xc`, `basis`, `disp`, `xtb_method`, `temperature_K`。校正時と同じにする（違うと実行時にエラー） |
| `sampling` | `n_conformers`（RDKit の配座数）, `n_keep`（xTB で最適化する数）, `n_orient`（複合体の初期配置数） |
| `resources` | `threads`, `max_memory_gb` |
| `calibration` | 校正 JSON のパス（`run` で必須） |
| `compounds[].id / smiles` | 必須。id は一意 |
| `compounds[].kind` | `neutral` / `salt` / `solvate`。省略時は SMILES から自動判定 |
| `compounds[].free_form_smiles` | フリー体。省略時は最大成分を中和したもの |
| `compounds[].charge / multiplicity` | 電荷・多重度の上書き（省略時は SMILES から） |
| `compounds[].sublimation_enthalpy_kJ_mol` | 固体 → 気相複合体のエンタルピー（あれば固体の値を出す） |

## 検証状況（2026-09-30）

- ローカル (WSL, PySCF 2.14 + tblite) で、校正 → 水和物・塩・中規模分子の `run` まで実行して動作を確認した。
- 校正 (B3LYP-D3(BJ)/def2-SVP, 参照 79 分子): RMSE(fit) 7.7, RMSE(LOO) 9.9 kJ/mol。結合補正なし（元素のみ）では約 33 kJ/mol だった。
- 実測時間: 370 基底関数（重原子 23）の DFT 一点計算が 4 スレッドで 351 秒。`cost.py` の見積もりはこれからの外挿で、
  100 原子超の分子での実測ではない。
- Vertex AI への実投入は未確認（`--dry-run` で投入内容の組み立てまで確認）。
- 確認したフリー体の値（アセトアミド −237.3、エチルアミン −48.3 kJ/mol）は校正セットに含まれる分子なので、独立な検証ではない。
  独立な精度は LOO RMSE を目安にする。

## ファイル

```
hf_dft/            本体 (species, conformers, engines, thermo, pipeline, runner, cost, storage)
jobs/              YAML の例
rxn_qc/            反応熱の本体 (job, engine, thermo, reaction, runner)
colab/             Colab ノートブックと生成スクリプト
tests/             PySCF・Psi4 なしで動く単体テスト (python tests/test_hf_dft.py, python tests/test_rxn_qc.py)
                   smoke.yaml は Psi4 の動作確認用
reference_set.csv  校正用の参照分子 (build_reference_set.py で再生成)
submit_vertex.py   Vertex AI へのジョブ投入
Dockerfile         hf_dft の実行イメージ
Dockerfile.psi4    rxn_qc の実行イメージ (cloudbuild.psi4.yaml でビルド、environment.psi4.yml が依存)
```
