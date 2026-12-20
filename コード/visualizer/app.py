"""バンドパスフィルタ特性可視化アプリ: ADS の部品特性解析の結果 (データ/csv/ADS_out.csv) をグラフで見る (Streamlit)。

    streamlit run コード/visualizer/app.py

サイドバーで部品 (Ref) を1つ選ぶと、その部品の値 (Val) を変えたときの fpeak・gain・img を、
チューニング電圧 (VTUNE12) ごとに色分けした線で表示する。最適化アプリ (コード/optimizer/) の
「特性グラフを表示」ボタンも、このファイルの関数 (characteristics_dashboard など) を使う。
単独で起動してデータを眺めることもできる。仕様は 2_Python構成.md §3.10。

初めて読む人向けのメモ:
  - データの形: 1行 = 「どの部品を (Ref)・いくつにして (Val)・VTUNE を何 V にしたか (VTUNE12)」と、
    そのときの特性。部品は1つずつ動かし、他の部品は公称値のまま (単体特性解析)。
      fpeak: 通過帯域の中心周波数 / fimg: イメージ周波数 / gain: 利得 [dB] / img: イメージ抑圧 [dB]
  - Streamlit: 画面で何か操作する (部品を選び直すなど) たびに、このファイルを上から下まで実行し直して
    画面を描き直す。重い CSV の読み込みは @st.cache_data で1回だけにしている。
  - Plotly: 拡大・縮小やマウスを乗せた値の表示ができるグラフのライブラリ。
    go.Scatter が1本の線、make_subplots が1枚の中にグラフを複数並べる枠。
  - このデータに fhimg・himg の列は無いので、表示しない (ユーザーの指示で削除)。
"""

import sys
from pathlib import Path  # ファイルの場所を扱う

import pandas as pd  # 表 (DataFrame) の読み込み・絞り込み
import plotly.colors
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# 読み込む CSV の場所。このファイル (コード/visualizer/app.py) から3つ上がリポジトリの一番上
DATA_PATH = Path(__file__).resolve().parent.parent.parent / "データ" / "csv" / "ADS_out.csv"


# @st.cache_data: 1回読んだ結果を覚えておき、画面を描き直すたびに CSV を読み直さない
@st.cache_data
def load_data() -> pd.DataFrame:
    """CSV を読み、列名と単位を整えた表を返す。"""
    # 部品名の列は見出しが "Unnamed: 0" のまま出力されている
    df = pd.read_csv(DATA_PATH).rename(columns={"Unnamed: 0": "Ref"})
    # CSV の周波数は Hz。表示は MHz にそろえる
    df[["fpeak", "fimg"]] = df[["fpeak", "fimg"]] / 1e6
    return df


def val_unit(ref: str) -> str:
    """部品番号から値の単位を返す。C で始まればコンデンサ (pF)、それ以外 (L) はコイル (nH)。"""
    return "pF" if ref.startswith("C") else "nH"


def color_map_for(vtune_values: list[float]) -> dict[float, str]:
    """VTUNE の値ごとの線の色 (VTUNE → 色) を作る。

    Viridis は紫 → 青 → 緑 → 黄と少しずつ変わる色の並び。VTUNE が低いほど紫、高いほど黄になる。
    2つのグラフで同じ色の対応を使うので、ここで1回だけ決める。
    """
    # 0 を避けて、白い背景でも薄すぎない色から使う
    colors = plotly.colors.sample_colorscale("Viridis", [0.18 + 0.82 * i / max(len(vtune_values) - 1, 1) for i in range(len(vtune_values))])
    return dict(zip(vtune_values, colors))


def characteristics_dashboard(df: pd.DataFrame, colors: dict[float, str], unit: str,
                              nominal: float | None = None) -> go.Figure:
    """上から fpeak・gain・img の3段のグラフ (横軸は部品の値)。VTUNE ごとに1本の線。

    df は選んだ部品の行だけ、colors は VTUNE → 色、unit は横軸の単位。fimg は表示しない (ユーザーの指示)。
    """
    columns = [("fpeak", "fpeak [MHz]"), ("gain", "gain [dB]"), ("img", "img [dB]")]  # 上から順 (列名, 縦軸の題名)
    # 3行1列の枠。shared_xaxes=True で横軸を共通にする (拡大すると全部そろって動く)
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        subplot_titles=[f"{column} vs Val" for column, _ in columns],
        vertical_spacing=0.08,
    )

    # groupby: VTUNE の値が同じ行ごとに分ける。1グループ = 1本の線
    for vtune, group in df.groupby("VTUNE12"):
        group = group.sort_values("Val")  # 線が左から右へつながるよう、値の小さい順に並べる
        # 凡例のグループ名。3段の線を同じグループにすると、凡例をクリックしたとき全部まとめて表示・非表示になる
        legend_group = str(vtune)
        for row, (column, _) in enumerate(columns, start=1):
            fig.add_trace(
                go.Scatter(
                    x=group["Val"],
                    y=group[column],
                    name=f"VTUNE12={vtune}V",
                    legendgroup=legend_group,
                    showlegend=(row == 1),  # 凡例は一番上の線だけで出す
                    line=dict(color=colors[vtune]),
                    mode="lines+markers",  # 線と点の両方を描く
                ),
                row=row,
                col=1,
            )

    fig.update_layout(
        height=850,
        legend=dict(title="チューニング電圧", groupclick="togglegroup"),
        margin=dict(t=60, b=40),
    )
    for row, (_, ylabel) in enumerate(columns, start=1):
        fig.update_yaxes(title_text=ylabel, row=row, col=1)
    if nominal is not None:  # 公称値 (デフォルト値) を縦の点線で示す
        fig.add_vline(x=nominal, line_dash="dot", line_color="#64748B",
                      annotation_text=f"公称 {nominal:g}{unit}", annotation_position="top")
    fig.update_xaxes(title_text=f"Val [{unit}]", row=3, col=1)  # 横軸は共通なので、一番下にだけ題名を付ける
    return fig


def nominal_value(ref: str) -> float | None:
    """部品の公称値 (デフォルト値)。optimizer/config.py の BASE_PARAMS から取る。無ければ None。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "optimizer"))
    try:
        import config as cfg
    except ImportError:
        return None
    return cfg.BASE_PARAMS.get(ref)


def default_window(values: list[float], nominal: float | None) -> tuple[float, float]:
    """スライダーの初期の表示範囲。公称値の 1/2〜2倍 (データの端で切る)。公称値が無ければ全範囲。"""
    if nominal is None:
        return values[0], values[-1]
    inside = [v for v in values if nominal / 2 <= v <= nominal * 2]
    return (inside[0], inside[-1]) if inside else (values[0], values[-1])


def characteristics_section(df: pd.DataFrame, key: str = "viz") -> pd.DataFrame:
    """部品の選択 + 表示範囲のスライダー + 3段グラフ。Val は 0.25〜50 と広いが、実際に振るのは公称値の近くだけなので、
    初期は公称値の近辺だけを表示する (幅が狭いぶん、近辺の変化が細かく見える)。スライダーで広げられる。"""
    ref = st.selectbox("Ref (部品) を選択", sorted(df["Ref"].unique()), key=f"{key}_ref")
    sub = df[df["Ref"] == ref]
    unit = val_unit(ref)
    nominal = nominal_value(ref)
    values = sorted(sub["Val"].unique())
    lo, hi = st.select_slider(
        f"表示する Val の範囲 [{unit}]", options=values, value=default_window(values, nominal),
        format_func=lambda v: f"{v:g}", key=f"{key}_range_{ref}",  # 部品ごとに別のスライダーにする
        help="初期値は公称値の 1/2〜2倍。広げると全範囲 (0.25〜50) も見られます。")
    filtered = sub[(sub["Val"] >= lo) & (sub["Val"] <= hi)]
    colors = color_map_for(sorted(sub["VTUNE12"].unique()))  # 範囲を変えても VTUNE の色は変えない
    st.plotly_chart(characteristics_dashboard(filtered, colors, unit, nominal), width="stretch",
                    key=f"{key}_chart")
    return filtered  # 表示中の範囲の行 (生データの表に使う)


def main() -> None:
    """画面を組み立てる (操作のたびに、ここが最初から実行し直される)。"""
    # ブラウザのタブの題名と、画面を横いっぱいに使う設定 (画面に何か描く前に1回だけ呼ぶ)
    st.set_page_config(page_title="バンドパスフィルタ特性可視化", layout="wide")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "optimizer"))
    import theme  # optimizer/theme.py と同じライトテーマを使う
    theme.apply()
    theme.header("ADS DATA VIEWER", "バンドパスフィルタ特性可視化アプリ",
                 "ADS シミュレーション結果 (データ/csv/ADS_out.csv) の部品特性解析データを表示します。")

    df = load_data()
    st.subheader("特性グラフ (fpeak・gain・img)")
    filtered = characteristics_section(df)

    with st.expander("生データテーブルを表示 (表示中の範囲)"):  # クリックで開く折りたたみの中に表を出す
        st.dataframe(filtered.reset_index(drop=True))


if __name__ == "__main__":
    main()
