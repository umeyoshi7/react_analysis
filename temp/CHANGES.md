# VOF alpha 保存性の修正点（修正箇所と修正前後）

対象: SM200 120 L / 95 rpm の VOF が、発達流れから 0.5 回転（t≈0.32 s）で保存性の基準（±2%）を外れる問題。
本書は、元のファイル一式に適用する変更の一覧である。検証は 430k セル・t≤0.33 s まで。

## 1. 原因（実測）

| # | 原因 | 根拠 |
|---|---|---|
| a | AMI の両側が alpha の面流束を別々に作る（自分のセル値・リミッター・補間した相手側セル値）。流出量と流入量が一致しない | AMI を挟む alpha 流束の和が通過量の 4.4% ずれる。保存比は t=0.09 s で 0.989 |
| b | AMI の面積・形状の不一致（snappyHexMesh のステーター側は円筒面積 +5.3%、半径 0.1012〜0.1112 m） | 形状だけ直しても損失は減らない（原因 a が残る）。ただし a を直す前提条件 |
| c | 圧力基準 `pRefCell 0` が AMI 円筒の底の縁のセルに当たる（並列ではプロセッサ 0 のローカル番号） | AMI 両側の体積流束のずれが、そのセルの連続の式の誤差（−17 s⁻¹）になる |

## 2. 修正箇所と修正前後

### 2.1 メッシュ（新規ファイルとして追加。既存の生成器は無変更）

| 項目 | 修正前 | 修正後 |
|---|---|---|
| ステーター生成 | Cartesian 背景ブロック（48³）を snappyHexMesh で切り出し。バッグ壁・AMI 円筒を snappy で作る | 29 ブロックの blockMesh。AMI 側の面はローター O-grid と同じ頂点・円弧・セル数（周方向 28、鉛直 22、上面 28×28 + 28×6） |
| snappyHexMesh | バッグ・バッフル・AMI 円筒 | **バッフルのみ**（y>0.2 m。AMI に触れない） |
| `AMI_stator` と `AMI_disk_stator` | snappy が作り、`createPatchDict.split` で上面を分離 | blockMesh が最初から別パッチで作る（split 不要）|
| `topoSetDict` | `rotating` ゾーンと AMI 上面の faceSet | `rotating` ゾーンのみ |
| AMI の面積（AMI1/AMI2、AMI3/AMI4）| 0.0771/0.0725、0.0337/0.0346 m² | 0.072544/0.072546、0.034609/0.034603 m² |
| AMI_weight（最小）| 0.55〜0.82 | 0.993〜0.9999（平均 1.000）|

追加ファイル: `oring_mesh/oring_blockmesh.py`（ブロック生成）、`make_oring_case.py`（既存の `generate_case.py` を出力先を変えて実行し、`blockMeshDict` / `snappyHexMeshDict` / `topoSetDict` を差し替え）、`mesh_oring.sh`（メッシュ手順）。品質: non-orthogonality 最大 53、skewness 最大 3.0（基準内）。

### 2.2 ソルバー（新ディレクトリ `solvers/twoLiquidMixingDyMFoamAMI/`。既存ソルバーは無変更）

| ファイル | 修正前 | 修正後 |
|---|---|---|
| `Make/files` | `EXE = .../twoLiquidMixingDyMFoam` | `EXE = .../twoLiquidMixingDyMFoamAMI`（`.C` も同名に）|
| `*.C` の include | `MULES.H` のみ | `CMULES.H`、`cyclicAMIFvPatch.H` を追加 |
| `alphaEqn.H` の移流 | `MULES::explicitSolve`（AMI 面も MULES が処理）| `alphaMethod implicitDC`（下記）。`alphaMethod MULES`（既定）は従来と同じ |

`implicitDC` の中身:

1. 内部面: 陰的 upwind + 高次補正を MULES（`MULES::correct`）で制限（有界・保存）。
2. AMI 面: 1 次精度の donor 流束を陽的に扱い、補正は 0（MULES が AMI 流束を触らない）。
3. `amiConsistentFlux yes`: 各側は自分の donor セル濃度 × 自分の体積流束を流出量とし、流入量は相手側セル濃度を AMI 補間（被覆率で割る）して自分の体積流束を掛け、**各向きの総量を相手側の流出量に合わせて再スケール**（0.8〜1.25 に制限）。
4. 診断: `amiFluxLog yes` で AMI 流束の和と AMI 面の最大クーラン数を出力。

### 2.3 VOF ケースの設定ファイル（既存の `vof_templates.py` が出力するもの）

| ファイル | 修正前 | 修正後 |
|---|---|---|
| `system/controlDict` `application` | `twoLiquidMixingDyMFoam` | `twoLiquidMixingDyMFoamAMI` |
| `system/fvSolution` の `"alpha.feed.*"` | `nAlphaSubCycles 1; nAlphaCorr 1;` と solver 設定 | 上記に `nLimiterIter 3; alphaMethod implicitDC; amiConsistentFlux yes;` を追加 |
| `system/fvSchemes` `divSchemes` | `div(phi,alpha) Gauss vanLeer;` | 同行の後に `div(phi,alphaUp) Gauss upwind;` を追加 |
| `system/fvSolution` の PIMPLE | `pRefCell 0; pRefValue 0;` | `pRefPoint (0.2517 0.1966 0.2517); pRefValue 0;`（AMI から遠い静かなセル。位置指定なのでプロセッサ分割に依存しない）|

`make_oring_case.py` の `patch_vof_case()` が、上記の `controlDict` / `fvSolution`（alpha 部分）/ `fvSchemes` の書き換えを出力先で行う。**`pRefPoint` への変更は `make_oring_case.py` に未実装**（検証は `verify_vof.sh` の `pref` で行った）。

## 3. 検証結果（430k セル、O-ring メッシュ）

| 項目 | 従来ソルバー | 新ソルバー |
|---|---|---|
| 保存比（t=0.08 s / 0.09 s）| 0.9950 / 0.9891 | 1.0001 / — |
| 保存比（t=0.25〜0.33 s）| — | 1.0000（横ばい）|
| alpha の下限 | — | −1e-4（基準 −1e-3 以内）。t>0.29 s で緩やかに低下 |
| 連成あり vs 受動スカラー（t≤0.2 s）| — | 保存比・回転ゾーン比・α 最大値の差は 0.3% 以内 |
| AMI 面の最大クーラン数 | — | 0.07 |

形状を直しただけ（従来ソルバー）では損失は改善しない（損失 ÷ 通過量: 旧 4.6%、O-ring 5.5%）。ソルバーの流束整合だけでは、AMI の被覆率のずれが残る。両方が揃って保存性が成立した。

## 4. 未解決・未実施

- **一様場テスト（α=0.5、滴下なし）で、AMI の隅の約 11 セルが 0.23〜0.47 に下がる。** 従来方式でも同じで、拡散・`pcorr` 許容誤差・基準セルを変えても変わらない。原因は未特定。滴下ありの run では発散せず完走した。
- 長時間（数十秒）・本番 740k セルでの実測、θ95 と AMI 面の 1 次精度による数値拡散の評価は未実施（この PC では不可、クラウドで実施）。
- Vertex AI の mesh / VOF ジョブ（`entrypoint_*.sh`、Docker）は新手順に未対応。バッフル無し低液量ケースは未検証。
- 本番で確認する項目: `conservation_pass`、`boundedness_pass`（alpha の下限）、AMI 隅の局所誤差が θ95 に効かないか。
