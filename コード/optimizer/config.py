"""バンドパスフィルタ定数最適化アプリの共通設定。

他のファイル (app.py・optimizer.py・surrogate.py など) は `import config as cfg` として、
ここに書いた値を `cfg.DATA_DIR` のように読む。数値を変えたいときは、まずこのファイルを見る。

用語:
  - Ref (リファレンス): 回路図の部品番号。C はコンデンサ (単位 pF)、L はコイル (単位 nH)。
  - VTUNE12: バリキャップ (電圧で容量が変わるダイオード) にかける電圧。これだけを動かして周波数を合わせる。
  - fpeak / gain / img: 予測したい3つの性能 (中心周波数 MHz・利得 dB・イメージ抑圧 dB)。
"""

from pathlib import Path

# --- フォルダとファイルの場所 ---
# __file__ はこのファイル自身の場所。そこから親をたどってフォルダを決めるので、どこから実行しても同じ場所を指す
PKG_DIR = Path(__file__).resolve().parent          # コード/optimizer/
ROOT_DIR = PKG_DIR.parent.parent                   # リポジトリの一番上 (01_code/)
DATA_DIR = ROOT_DIR / "データ"                      # データ (CSV・カード・測定の記録) の置き場所
CSV_DIR = DATA_DIR / "csv"                         # 学習データ (ADS のシミュレーション結果の CSV)
MULTI_DIR = CSV_DIR                                # 狭域マルチスイープの CSV (01〜09_*.csv) の場所
SINGLE_CSV = CSV_DIR / "ADS_out.csv"              # 単体特性解析 (1部品ずつ動かした) の CSV
MODEL_DIR = PKG_DIR / "models"                     # 学習したサロゲートモデルの保存先

# --- 部品と入出力 ---
# モデルに入れる部品の一覧 (この順番で表の列を並べる)
REFS = [
    "C1", "C2", "C3", "C4", "C5", "C6", "C7",
    "C8", "C9", "C10", "C11", "C12", "C13",
    "L1", "L2", "L3",
]
FEATURES = REFS + ["VTUNE12"]          # モデルの入力 (特徴量) = 部品16個 + VTUNE
TARGETS = ["fpeak", "gain", "img"]     # モデルの出力 (予測する性能)。出力ごとに別のモデルを学習する

# 400MHz版BPFの公称定数 (コンデンサはpF、コイルはnH)
BASE_PARAMS = {
    "C1": 12, "C2": 27, "C3": 6, "C4": 2, "C5": 27, "C6": 6, "C7": 4,
    "C8": 18, "C9": 4, "C10": 4, "C11": 18, "C12": 2, "C13": 10,
    "L1": 27, "L2": 27, "L3": 11,
}

# 狭域マルチスイープCSVのVal1/Val2/Val3がどのRefに対応するか
# (各CSVの実レンジと、単体スイープ・他群との感度照合で確認済み。
#  fpeak 群の C5 と L2 は公称値・範囲が同じで値では区別できないため、fpeak の傾き
#  (L2 約 -8.2、C5 約 -1.5 MHz/単位) と gain群・img群の L2 との突き合わせで確認した)
# 対応を変えたら、モデルの再学習 (surrogate.py) とナレッジカードの再生成 (build_knowledge.py) が必要。
MULTI_GROUPS = {
    "fpeak": {
        "files": ["01_fpeak_fL_out.csv", "02_fpeak_fM_out.csv", "03_fpeak_fH_out.csv"],
        "val_refs": ["C5", "C6", "L2"],
    },
    "gain": {
        "files": ["04_gain_fL_out.csv", "05_gain_fM_out.csv", "06_gain_fH_out.csv"],
        "val_refs": ["C12", "L2", "C6"],
    },
    "img": {
        "files": ["07_img_fL_out.csv", "08_img_fM_out.csv", "09_img_fH_out.csv"],
        "val_refs": ["C6", "L2", "C4"],
    },
}

# 探索する支配的部品の数。学習済みサロゲートのSHAP寄与率から自動で選ぶ (importance.py、1_プロジェクト概要.md §3.3)。
# 選んだ部品は「1組の定数」として同時に探索する (周波数の上中下はVTUNEだけで合わせ込むため)。
SHAP_TOP_K = 3

# 2025年の実践編でSHAPを見て手で選んだ3部品。今は SHAP_TOP_K の自動選定が同じ組を返す。
# 自動選定を使わない経路 (optimize() の parts 省略時) の既定として残す。
TUNED_PARTS = ["L2", "C6", "C4"]

# 単体特性解析 (データ/csv/ADS_out.csv) でのスイープ範囲。
# 学習データがこの範囲をカバーしているため、個別の探索レンジを決めていない部品の既定値に使う。
FULL_SWEEP_RANGE = (0.25, 50.0)

# 固定の探索レンジ (CLIの --fixed。画面では選べない)。
# L2/C6/C4 は 2025年に、既定目標 (485MHz) での最適解の位置を事前に知った上で人が設定した範囲 (答えを知っているので、
# 実際の設計で最初から使える範囲ではない。比較の参考値)。それ以外の部品は単体特性解析のスイープ範囲 (FULL_SWEEP_RANGE)。
# 通常は search_range.py が、広いスイープ範囲から目標ごとに範囲を絞る (1_プロジェクト概要.md §3.5)。
# どの部品も (単独 or 任意の組み合わせで) 探索対象に選べる。
SEARCH_RANGE = {ref: FULL_SWEEP_RANGE for ref in REFS} | {
    "L2": (18.0, 27.0),
    "C6": (6.0, 10.0),
    "C4": (0.5, 3.5),
}

# 探索範囲の自動決定 (search_range.py、1_プロジェクト概要.md §3.5)。選んだ部品を1部品ずつサロゲートで走査して範囲を決める。
AUTO_RANGE_GRID_POINTS = 160        # 走査グリッドの点数 (FULL_SWEEP_RANGE を対数等間隔に分割)
AUTO_RANGE_PASSES = 2               # 起点を探す走査を全部品について何周するか
AUTO_RANGE_DELTA = 0.5              # 範囲に含める違反量の幅 (起点の違反量 + この値 以下で連続する区間)
AUTO_RANGE_SCALE = {"err": 5.0, "gain": 3.0, "img": 10.0}  # 違反量の単位 (誤差MHz・gain不足dB・img不足dB をこれで割って足す)

# 設計目標 (実践編①の設計条件)
DEFAULT_CENTER_MHZ = 485.0
DEFAULT_BANDWIDTH_MHZ = 70.0        # 下限450MHz 〜 上限520MHz
GAIN_MIN_DB = 5.0                   # 既存400MHz版と同程度 (5〜12dB) の下限
IMG_MIN_DB = 50.0                   # イメージ除去比の下限

# バリキャップの印加電圧範囲。この範囲内のVTUNEだけで上中下の周波数に合わせ込む
VTUNE_RANGE = (0.5, 4.5)
VTUNE_STEP_SEARCH = 0.05            # 探索中の走査刻み
VTUNE_STEP_FINAL = 0.01             # 最終解の走査刻み

# 市販部品の値の刻み (E12系列)。1〜10の間の12個の値で、これに 10 のべき乗を掛けた値が買える
# (例: 2.2pF, 22pF, 220pF)。探索で出た半端な値を、ここに一番近い値へ丸める
E12_SERIES = [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2]

# 各目標周波数に合わせ込めたとみなす許容誤差
DEFAULT_TOLERANCE_MHZ = 5.0

# 解の「良さ」の点数の重み。gain・img・周波数誤差の重み付きの和で計算するときに使う
# (gain と img を同じだけ重視し、誤差は少し減点する)
SCORE_WEIGHTS = {"gain": 0.5, "img": 0.5, "err": 0.3}


def targets_from_band(center_mhz: float, bandwidth_mhz: float) -> list[float]:
    """中心周波数と帯域幅から、下限・中心・上限の3点を作る。"""
    half = bandwidth_mhz / 2
    return [center_mhz - half, center_mhz, center_mhz + half]


def unit_of(ref: str) -> str:
    """部品番号から単位を返す。C で始まればコンデンサなので pF、それ以外 (L) はコイルなので nH。"""
    return "pF" if ref.startswith("C") else "nH"
