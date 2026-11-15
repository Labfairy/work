2つのMOL＋処理済みPDBから膜タンパク質の相対結合自由エネルギーを計算
==================================================================

Pythonだけの環境への導入: INSTALL_ENVIRONMENT.txt
導入・実行・再開・FEP実行後の解析を順に行う手順: RUN_AND_ANALYSIS.txt

入力は inputs/ の参照MOL・比較MOL・処理済みPDBの3ファイルと conditions.ini。
このディレクトリだけを別の場所へコピーできる。親ディレクトリのスクリプト、
snapshots、既存電荷JSON、COMPLETE.jsonには依存しない。
同梱例は ligand_3d → ligand2_3d。3リガンドをまとめて計算する版ではない。

処理の流れ
----------
MOL/PDB → 共通部分の自動対応 → AM1-BCC電荷 → POPC膜 → 共通原子を揃えたhybrid構築
        → 各λで最小化・平衡化 → 複合体側/溶媒側のHREX → MBARとBAR推定

新規計算時は電荷を一度だけ計算し、両legで同じ電荷と対応を利用する。
Molecule・Modeller・Hybridオブジェクトを関数間で渡す。
工程間受け渡し用のJSONやファイルのハッシュ検証は使用しない。
元のコードの物理モデルを基に、保存・再開・入力の仕組みを組み直したもの。
乱数の割当や保存方法は異なり、元計算との軌跡の数値的一致は目的としない。

開始方法
--------
必要パッケージが導入され、有効化された計算環境で:
  bash run.sh --plan
  bash run.sh

--planは標準Pythonのみで実行可能。入力ファイルの存在と条件の数値を確認し、
予定を表示する。分子の化学的妥当性・GPU動作は本実行時に確認する。
Pythonを明示する場合:
  export OPENMM_BUILD_PYTHON=/path/to/environment/bin/python
  bash run.sh
AmberTools実行ファイルも必要なので、対応環境のbinをPATHに含めること。

Pythonのみの別PC（Linux x86_64 / WSL2）では同梱のインストーラーを使用:
  bash install_environment.sh --plan
  bash install_environment.sh --solve-only
  bash install_environment.sh
  bash run_installed.sh --plan
  bash run_installed.sh

インストーラーはBash、Python>=3.8（ssl/bz2含む）、CA証明書、ネット接続が必要。
計算用Pythonは3.12.16を含め environment/requirements-conda.txt の版を導入。
NVIDIAドライバはOS側で別途必要。版の配布状況と新規導入はこの作業環境では
DNS制限により未検証。インストール済み環境でも実計算の動作確認が必要。
インストーラー内部とcondaにはJSON記録があるが、FEP入力のJSON依存とは別。

入力と条件
----------
conditions.iniの[inputs]にreference、target、receptorを指定する。
相対パスはINIの置き場所基準。異なる入力でもファイル名の固定はない。
新しい計算は新しい出力ディレクトリへ:
  bash run.sh --config conditions.ini --output results_pair2

・MOLは水素明示、立体化学確定、3D配座付き。
・PDBは欠損・プロトン化・末端処理済みで、膜法線がZ、膜中心がZ=0の向き。
・参照MOLは受容体に対して配置済みの結合ポーズであること。
・このプログラムはドッキングや未処理PDBの修復を行わない。
・[mapping] core_pairs = auto が既定。RDKitで最大共通重原子部分構造を探索し、
  元素・形式電荷・結合次数・環の対応を考慮する。原子番号が異なっていてもよい。
  最大共通部分と対称性による候補を列挙し、剛体重ね合わせ後のRMSDが小さい
  対応を選ぶ。候補評価では元の座標を変更しない。最初から座標が一致している
  必要はない。RMSDが1e-6 Å以内で同点なら原子番号順で選び、同点数を記録する。
  立体中心の明示的なR/S不一致は除外する（保守的な判定）。
  探索30秒超過、対称候補が多すぎる場合、共通重原子3個未満なら停止する。
  自動対応がFEPに適切かはatom_mapping.csvとmapping_notes.txtで確認する。
  手動指定したい場合は core_pairs = 0:0,1:1,... と列挙できる。
  番号はMOL全体のゼロ始まり原子番号（水素を除いて振り直した番号ではない）。
  対応する結合水素も追加し、共通部を固定して比較リガンドの残りをMMFF最適化。
・正味電荷が変わる変換と共通コアの結合次数変更は非対応。
・CPUも指定できるが、膜と多数λの本計算には長時間かかる。既定はCUDA。

既定の物理モデルと計算量
------------------------
ff14SB / Lipid17 / TIP3P / OpenFF Sage 2.2.1、AM1-BCC。
水以外の水素の質量を3 amuにするHMRを使用。
PME、カットオフ1 nm、HBonds拘束、水は剛体、溶媒側padding 1.5 nm。
POPC正方形パッチ、一辺+4 Å、XY padding 5.8 Å、Z padding 8 Å。
310 K、1 bar、complexはXY等方/Z自由の膜barostat、solventは等方barostat。
λ=0,0.1,...,1の11状態。各状態を個別に最小化した後:
  100/150/200/250/310 Kで各20 ps昇温
  拘束強度1000/100/10 kJ mol^-1 nm^-2で500/1000/2000 ps NPT
  無拘束NPT 1000 ps、4 fs
合計4.6 ns/λ/leg（両leg合計101.2 ns）。
HREXは4 fs ×250 step/iteration、6000 iterations。
各replica 6 ns（最初の1 nsを最低限除外、production 5 ns）。
11 replicas×2 legsでHREX合計132 ns。上記平衡化と合計233.2 ns相当。
GPU/系サイズに依存するため実時間の保証はない。
電荷・膜生成は追加の計算。膜挿入の内部乱数は完全には制御されない。
λ途中の総電荷はcharge_vs_lambda.csvへ出力。従来と同じλ関数であり、
端点電荷が同じでも中間状態は非中性になり得る。有限サイズ補正は追加していない。

途中停止と再開
--------------
原子対応のみ先に確認する（RDKitが必要。電荷付与・膜生成・MDは行わない）:
  bash run.sh --map-only --output mapping_preview
  bash run.sh --resume --output mapping_preview
後者は、確認済みのコピー入力とrun.iniを使って本計算を開始する。

  bash run.sh --stop-after build
  bash run.sh --resume --stop-after equilibrate
  bash run.sh --resume
  bash run.sh --analyze-only

出力先を指定した場合は再開時にも同じ --output を指定する。
新規計算では出力先にrun.iniと入力3ファイルをコピーする。
--resume/--analyze-onlyは出力先のrun.iniとコピー入力を使う。
元のconditions.iniの変更は再開に反映しない。保存されたrun.iniは編集せず、
条件を変えるときは新しい出力先で開始する。ハッシュ照合は実施しない。

両legのhybrid作成後は、system.xml・CIF・NPZから再開する。
平衡化は進行中のstageのOpenMM checkpointから再開し、λ完了時はState XMLを残す。
HREXはNetCDF checkpointから再開する。同時に同じ出力へ書く実行はロックで防止。
膜生成や電荷計算の途中では再開状態を保存しないため、その部分は再計算する。
checkpointは同一ソフトウェア/GPU等の環境を前提とする。別PCへの移設後に
バイナリcheckpointからの再開ができるとは限らない。
stageのDCD/CSVは記録用。中断時にcheckpointより先の記録が残る可能性があり、
平衡化DCD/CSVをそのまま自由エネルギー解析へ流用しない。

主な出力（results/）
--------------------
run.ini / inputs/                 実際に使用した条件と元入力
reference_charged.sdf / target_charged.sdf  電荷・整列後ポーズの確認用
atom_mapping.csv                  リガンド間の原子対応
mapping_notes.txt                 自動/手動、共通原子数、候補数、RMSD、同点数
membrane.cif                      構築した膜系
complex/, solvent/
  system.xml / hybrid.cif          hybrid構造と計算系
  restart_arrays.npz               正確な座標・ボックス・必要な原子番号群
  built.ok                        上記の保存完了を示す小さなテキスト
  charge_vs_lambda.csv            λごとの総電荷
  equilibration/                  状態XML、進行中checkpoint、熱力学CSV、DCD
  samples.nc / samples_checkpoint.nc    HREXサンプルと再開状態
  overlap.csv / analysis_samples.csv   状態間重なりと採用サンプル情報
  bar_windows.csv                 隣接λごとのBAR推定と誤差（method=both）
free_energy.csv                   各legのΔGと相対結合ΔΔG
analysis_notes.txt                符号と誤差の説明
run.log                           ライブラリの実行ログ（進捗は端末にも表示）

ΔΔG = ΔG_complex - ΔG_solvent = ΔG_bind(target) - ΔG_bind(reference)。
負ならtargetの結合が有利。各リガンドの絶対結合自由エネルギーではない。
MBARは自動平衡化判定・相関に基づく間引きを行う。両legが独立として誤差を合成。
BARは同じ採用iterationで状態割当を使い、隣接λの推定を合計する。
隣接窓の誤差は相関するため、合計BARの誤差は未推定（CSV空欄）。
完了・標準誤差だけで収束を判断しない。重なり、時間依存、独立反復を確認する。

コード構成
----------
workflow.py: 一括実行、入力コピー、再開
fep/config.py: 設定検証（標準Pythonのみ）
fep/preparation.py: 電荷・対応・膜・hybrid
fep/mapping.py: 自動共通部分探索と原子対応候補選択
fep/dynamics.py: 平衡化・HREX
fep/analysis.py: MBAR・BAR
fep/common.py: λ関数・接触距離計算

検証
----
標準Python: python3 -m unittest discover -s tests -p test_config.py -v
計算環境: python tests/test_science.py -v
計算環境: python tests/test_dynamics.py -v
計算環境: python tests/test_mapping.py -v
構文・--plan・設定と入力コピーのテストを実施。
実分子の膜生成から本番HREXまでの通し実行は未実施。検証結果はTEST_RESULTS.txt参照。

参照
----
電荷を一度付与して再利用する方法:
https://docs.openfree.energy/en/latest/how_to_guides/user_charges.html
HREX解析:
https://openmmtools.readthedocs.io/en/stable/api/generated/openmmtools.multistate.MultiStateSamplerAnalyzer.html
BAR:
https://pymbar.readthedocs.io/en/latest/other_estimators.html
自動共通部分探索と重ね合わせ:
https://www.rdkit.org/docs/source/rdkit.Chem.rdFMCS.html
https://rdkit.org/docs/source/rdkit.Chem.rdMolAlign.html
