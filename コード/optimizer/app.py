"""自動設計補助チャット: 今の対象はバンドパスフィルタの定数探索 (Streamlit + Dify API + Optuna)。

画面の一番上の「サロゲートモデルを構築」ボタンでモデルを学習する (起動時には自動で学習しない。
モデルが無い間は設計タブの入力が無効)。その下は「設計」と「熟練者ナレッジ」の2タブ。
設計タブ: チャットで帯域を伝えると、Dify の設計チャットフローが意図を振り分けて設計条件を集め
(足りなければ聞き返す)、そろった条件を要約で表示する。ユーザーが確認して (条件を変えるときはチャットで指示)
「この条件で探索」を押すと、「探索の設定」で選んだ部品の探索範囲をサロゲートの走査で決め (自動範囲、search_range.py)、
裏でOptunaがその範囲で「1組の部品定数 + VTUNEのみでの合わせ込み」を満たす定数を探索する。
部品と範囲は LLM に決めさせない (探索計画アプリは 2026-12-04 に削除)。
設計の Dify (設計チャットフロー) は必須で、APIキーを確認できないと探索に進めない。
熟練者ナレッジタブ: 経験カードを検索する別の Dify アプリに質問する。

    streamlit run コード/optimizer/app.py

--------------------------------------------------------------------------------
初めて読む人向けのメモ
--------------------------------------------------------------------------------
■ 用語
  - サロゲートモデル: 回路シミュレーション (ADS) の結果を学習した「代わりの計算モデル」。
    部品定数と VTUNE (同調電圧) を入れると、fpeak (中心周波数)・gain (利得)・img (イメージ抑圧) を
    一瞬で予測する。シミュレーションを毎回回さなくてよいので、何百回でも試せる。
  - Optuna: 「良い値の組み合わせ」を自動で探してくれるライブラリ。何度も値を試して (= 試行 / trial)、
    結果の良さそうな方向へ探す範囲を寄せていく。
  - Dify: LLM (大規模言語モデル) のアプリを画面上で組み立てられるサービス。このアプリからは API で呼ぶ。
    ここでは「文章から設計条件を取り出す (部品傾向の質問にも答える)」「経験ノウハウの質問に答える」の2役に使う。
    部品定数や探索範囲の数値は Dify に決めさせない。
  - ナレッジ / カード: Dify に登録した短い文書。部品の傾向や経験談などを1枚ずつ「カード」として登録する。
  - E12系列: 市販されている部品の値の刻み (1.0, 1.2, 1.5, 1.8, 2.2 …)。探索で出た半端な値を、
    実際に買える値に置き換えるのに使う。

■ Streamlit の動き方 (ここを知っていると読みやすい)
  - Streamlit は、ボタンを押す・文字を入力するなど画面で何か操作するたびに、
    このファイルを「上から下まで丸ごと」実行し直して画面を描き直す。
  - そのため、実行し直しても消えてほしい値 (チャットの履歴など) は st.session_state に入れておく。
    st.session_state はブラウザのタブごとに残る辞書のようなもの。
  - st.rerun() は「今すぐ最初から実行し直す」命令。履歴を更新した直後に呼んで、画面に反映させる。
  - @st.cache_resource / @st.cache_data を付けた関数は、同じ引数なら前回の結果を使い回す
    (重いモデルの読み込みや、API の問い合わせを毎回やらないため)。

■ このファイルの並び
  1. import と定数
  2. サロゲートモデルの読み込み・構築 (画面の一番上のボタン)
  3. ナレッジ登録の失敗の表示・特性グラフのボタン・接続確認
  4. 結果の表とグラフを作る関数
  5. 探索の実行と結果の表示
  6. チャットのメッセージ表示と、Dify への問い合わせ
  7. 画面の組み立て (ファイルの最後。ここが実際に上から順に実行される本体)
"""

from __future__ import annotations  # 型ヒント (list[str] など) を古い Python でも書けるようにするおまじない

import importlib.util  # 別フォルダの app.py をファイルの場所から読み込む
import re  # 正規表現 (文字列のパターン置換) に使う
from pathlib import Path  # ファイルの場所
from datetime import datetime  # モデルを作った日時の表示に使う

import numpy as np  # 数値計算 (等間隔の数列を作るなど)
import pandas as pd  # 表 (DataFrame) を作って画面に表示する
import plotly.graph_objects as go  # グラフを描く
import streamlit as st  # Web 画面を作るライブラリ
from dotenv import load_dotenv  # .env ファイルに書いた API キーなどを環境変数として読み込む

# 以下は同じフォルダ (コード/optimizer/) にある、このプロジェクト自身のファイル
import config as cfg  # 部品の一覧・探索範囲・フォルダの場所などの設定値
import knowledge_sync  # カードを作り直して Dify のナレッジに登録する処理
import optimizer  # Optuna で部品定数を探索する処理
import theme  # 画面の見た目 (ライトテーマの CSS・グラフの配色)
import search_range  # サロゲートで1部品ずつ動かして、探索範囲を自動で決める処理
import surrogate as surrogate_module  # サロゲートモデルの学習・保存・読み込み
from dify_client import (Clarification, DifyClient, DifyError, Instruction,
                         KnowledgeAnswer, Reply)  # Dify の API を呼ぶ処理と、その返り値の型

# リポジトリ直下の .env を読み込む (DIFY_API_KEY などがここで使えるようになる)
load_dotenv(cfg.ROOT_DIR / ".env")

# 画面に出す日本語のラベル。キー (左) は Dify やプログラム内部で使う名前、値 (右) は画面の表示
POSITION_LABELS = ["下限", "中心", "上限"]  # 帯域の3点 (下端・中心・上端) の呼び名
# 熟練者ナレッジタブの入力例 (履歴が空のときにボタンで出す)
KNOWLEDGE_EXAMPLES = [
    "RX-400 で基板を改版したときに起きた問題は?",
    "A社のインダクタで起きた問題を教えて",
    "夏場や高温で市場クレームになった機種は?",
    "可変容量ダイオードの工程変更で困った例はある?",
]
# 設計タブの入力例 (履歴が空のときにボタンで出す。押すと設計チャットフローに送る)
DESIGN_EXAMPLES = [
    "BPFを設計したい",
    "中心450MHz、帯域60MHzのBPF",
    "L2を大きくするとfpeakはどうなる?",
    "中心470MHz、帯域80MHz、ゲイン8dB以上のBPF",
]
# 狭域マルチスイープで同時に振った3組 (config.py の MULTI_GROUPS) のうち、探索の初期値と同じ組。
# これ以外の部品を足す・入れ替えると、同時に振ったデータの無い組み合わせが増える (1_プロジェクト概要.md §1)
COSWEPT_PARTS = ("L2", "C6", "C4")
KNOWLEDGE_GUIDE ="経験・失敗・量産のノウハウについての質問は、「熟練者ナレッジ」タブに入力してください。"

# ブラウザのタブに出るタイトルとアイコン、画面幅 (wide = 横いっぱいに使う)。
# Streamlit の決まりで、画面に何か描く命令より前に1回だけ呼ぶ。
VISUALIZER_APP = Path(__file__).resolve().parent.parent / "visualizer" / "app.py"  # 特性グラフの関数の置き場

st.set_page_config(page_title="自動設計補助チャット", page_icon="🎛", layout="wide")
theme.apply()  # ライトテーマの CSS とグラフの既定の見た目


# ==============================================================================
# 2. サロゲートモデルの読み込み・構築
# ==============================================================================

# @st.cache_resource: 一度読み込んだモデルを覚えておき、画面を描き直すたびに読み込み直さない。
# max_entries=1 なので、覚えておくのは最新の1つだけ。
@st.cache_resource(show_spinner="サロゲートモデルを読み込んでいます", max_entries=1)
def get_surrogate(version: int):
    """保存済みモデルを読み込む。version (ファイルの更新時刻) が変わる (作り直す) と読み直す。"""
    # version は中身では使わないが、引数が変わると「別の呼び出し」とみなされて読み直しが起きる。
    # ファイルの更新時刻を渡すことで「モデルを作り直したら自動で新しい方を読む」仕組みにしている。
    cached_auto_ranges.clear()  # 前のモデルで決めた探索範囲は使わない
    return surrogate_module.load()


def load_surrogate():
    """(モデル, 読み込みの失敗理由) を返す。まだ作っていなければ (None, "")。ここでは学習しない。"""
    path = surrogate_module.MODEL_FILE  # 保存したモデルのファイルの場所
    if not path.exists():
        return None, ""  # まだ一度も構築していない
    try:
        # st_mtime_ns = ファイルの更新時刻 (ナノ秒)。作り直すと値が変わる
        return get_surrogate(path.stat().st_mtime_ns), ""
    except Exception as exc:  # 壊れたファイル・ライブラリの版違いなど。作り直せるように画面は止めない
        return None, f"{type(exc).__name__}: {exc}"


def build_surrogate() -> None:
    """モデルを学習して保存し、ナレッジ登録を設定していれば続けて登録する。"""
    # 進み具合を示すバー (0.0〜1.0)
    bar = st.progress(0.0, text="学習データを読み込んで、サロゲートモデルを学習しています")
    last = cfg.TARGETS[-1]  # 最後に学習する出力 (これが終わると SHAP の計算に入る)

    def progress(target: str, rate: float) -> None:
        # surrogate_module.build() が、1つ学習し終えるたびに呼んでくれる関数 (コールバック)。
        # 学習で全体の9割まで進め、残り1割は保存・登録の分として空けておく
        text = "部品の重要度 (SHAP) を計算して保存しています (数分かかることがあります)" if target == last else f"{target} のモデルを学習しました"
        bar.progress(rate * 0.9, text=text)

    try:
        surrogate_module.build(progress)  # 学習して、ファイルに保存する
    except Exception as exc:  # データの不足・形式の誤りなど。理由を画面に出す
        bar.empty()  # 途中のバーを消す
        st.error(f"サロゲートモデルを構築できませんでした: {type(exc).__name__}: {exc}\n\n"
                 f"`{cfg.DATA_DIR.name}/{cfg.CSV_DIR.name}/` の CSV を確かめて、もう一度押してください。")
        return
    bar.progress(1.0, text="サロゲートモデルを保存しました")
    # .env にナレッジ登録用のキーがあれば、新しいモデルに合わせてカードも作り直して登録する
    if knowledge_sync.DatasetClient().configured:  # 失敗は render_sync_error() が画面に出す
        with st.spinner("カードを作り直して Dify に登録しています (1分〜数分)"):
            knowledge_sync.sync()
    # rerun すると画面が描き直されて今のメッセージが消えるので、「完了した」印を session_state に残し、
    # 描き直した後の build_button() で成功メッセージを出す
    st.session_state.build_done = True
    st.rerun()


def build_button() -> None:
    """画面の一番上に置く、モデルを作るボタン (作り直すときも同じ)。"""
    path = surrogate_module.MODEL_FILE
    exists = path.exists()
    # 右の補助欄に縦に並べる (ボタンの下に説明文)
    col_button = col_note = st
    # st.button は「押された回の実行だけ True」を返す
    clicked = col_button.button(
        "サロゲートモデルを構築",
        # まだモデルが無いときは目立つ色 (primary) にして、最初に押すボタンだと分かるようにする
        key="build_surrogate", type="secondary" if exists else "primary", width="stretch",
        help="データ/csv/ の CSV を学習してモデルを作ります (surrogate.py と同じ)。"
             "ナレッジ登録を設定していれば、続けてカードを作り直して登録します。")
    if exists:
        built = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        col_note.caption(f"最終構築: {built} (`{cfg.DATA_DIR.name}/{cfg.CSV_DIR.name}/` の CSV を差し替えたら、もう一度押してください)")
    else:
        col_note.caption("まだモデルがありません。最初に押してください。")
    if clicked:
        build_surrogate()
    # build_surrogate() が残した「完了した」印があれば、成功を表示して印を消す (pop = 取り出して削除)
    if st.session_state.pop("build_done", False):
        st.success("サロゲートモデルを構築しました。")


# ==============================================================================
# 3. ナレッジ登録の失敗の表示・特性グラフのボタン・Dify への接続確認
# ==============================================================================

def render_sync_error() -> None:
    """傾向カードの直近の自動登録が失敗しているときだけ表示する。"""
    if not knowledge_sync.DatasetClient().configured:
        return  # 登録用のキーを設定していない (登録を使わない) ときは何も出さない
    report = knowledge_sync.last_report()  # 前回の登録結果 (ファイルに記録されている)
    if report is None or report.status != "error":
        return  # 成功している・まだ登録していないときは何も出さない (異常のときだけ表示する方針)
    st.error(f"ナレッジの登録に失敗しています ({report.at}): {report.message}\n\n"
             + "".join(f"- {line[:200]}\n" for line in report.errors)  # 長いエラーは200文字で切る
             + "\n直したら、右の「サロゲートモデルを構築」を押し直すか、"
               "`python コード/optimizer/knowledge_sync.py` で登録だけをやり直してください。")


def sensitivity_graph_section() -> None:
    """「特性グラフを表示」ボタン (右の補助欄)。押すとグラフをダイアログ (画面の手前の窓) で出す。"""
    col_button = col_note = st
    if col_button.button("特性グラフを表示", key="show_sensitivity", width="stretch",
                         help="データ/csv/ADS_out.csv の部品単体の特性解析を、部品 (Ref) を選んで表示します (visualizer/app.py と同じグラフ)。"):
        sensitivity_graph()
    col_note.caption("ADS の部品単体の特性解析 (fpeak・gain・img と部品の値の関係) をグラフで見ます。")


# @st.dialog: 画面の手前に開く窓。会話が長くても、スクロールせずにグラフを見られる。
# 窓の中の操作 (部品の選択など) は窓の中だけ描き直すので、窓は開いたままになる
@st.dialog("特性グラフ (部品単体の特性解析)", width="large")
def sensitivity_graph() -> None:
    """「特性グラフを表示」を押したときのグラフ (visualizer/app.py の関数をそのまま使う)。"""
    # optimizer/app.py と同じ名前の app.py なので、import せずファイルの場所から読み込む
    spec = importlib.util.spec_from_file_location("visualizer_app", VISUALIZER_APP)
    viz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(viz)  # main() は __name__ == "__main__" のときだけ動くので、ここでは画面は変わらない
    try:
        df = viz.load_data()
    except FileNotFoundError:
        st.error(f"{viz.DATA_PATH} が見つかりません。")
        return
    viz.characteristics_section(df, key="sensitivity")


def recheck_button(key: str) -> None:
    """「接続を再確認」ボタン。覚えていた確認結果を消して、Dify にもう一度問い合わせる。"""
    # key: 同じボタンを2つのタブに置くので、Streamlit が区別できるように別々の名前を付ける
    if st.button("接続を再確認", key=key):
        check_dify_keys.clear()  # キャッシュ (前回の確認結果) を消す
        st.rerun()


# @st.cache_data: 同じ引数なら前回の計算結果を返す。引数名が「_」で始まるもの (_model) は
# 比較に使われない (モデルのような大きなオブジェクトは比較できないため)。
@st.cache_data(show_spinner=False, max_entries=32)
def cached_auto_ranges(_model, parts: list[str], targets_mhz: list[float], spec) -> search_range.RangeResult:
    """同じ部品・目標・仕様なら自動範囲を計算し直さない。_model はキーに含まれないので、get_surrogate() で clear() する。"""
    return search_range.auto_ranges(_model, parts, targets_mhz, spec)


# ttl=600: 結果を覚えておくのは600秒 (10分) だけ。過ぎたら自動でもう一度問い合わせる
@st.cache_data(show_spinner="Dify のAPIキーを確認しています", ttl=600)
def check_dify_keys(api_base: str, api_key: str,
                    knowledge_api_key: str, knowledge_api_base: str) -> dict[str, str]:
    """2つのAPIキーを Dify に問い合わせて確かめる (10分間は結果を再利用。「再確認」ボタンで消す)。"""
    # 返り値は {キーの名前: 問題の説明} の辞書。問題が無いキーは空文字 ""
    return DifyClient(api_key, api_base, knowledge_api_key, knowledge_api_base).check_keys()


# ==============================================================================
# 4. 結果の表とグラフを作る関数
# ==============================================================================

def make_spec(instruction) -> optimizer.Spec:
    """設計条件 (Instruction) から、合否の判定に使う仕様 (許容誤差・gain と img の下限) だけを取り出す。"""
    return optimizer.Spec(
        tolerance_mhz=instruction.tolerance_mhz,
        gain_min_db=instruction.gain_min_db,
        img_min_db=instruction.img_min_db,
    )


def position_labels(n: int) -> list[str]:
    """目標の点の呼び名。3点なら「下限・中心・上限」、それ以外の数なら「点1, 点2, …」。"""
    return POSITION_LABELS if n == len(POSITION_LABELS) else [f"点{i + 1}" for i in range(n)]


def parts_text(parts: dict[str, float], fmt: str = "g") -> str:
    """部品定数を「C5 = 2.2 pF / L2 = 15 nH」のような1行の文字列にする。fmt は数値の書式 (".2f" なら小数2桁)。"""
    return " / ".join(f"{ref} = {value:{fmt}} {cfg.unit_of(ref)}" for ref, value in parts.items())


def design_table(design: optimizer.Design, spec: optimizer.Spec) -> pd.DataFrame:
    """1つの設計案について、目標の点ごとの予測値と合否を表にする (画面の表の1行 = 帯域の1点)。"""
    return pd.DataFrame({
        "": position_labels(len(design.targets_mhz)),
        "目標 [MHz]": design.targets_mhz,
        "予測fpeak [MHz]": [round(f, 1) for f in design.freqs_mhz],
        "誤差 [MHz]": [round(e, 1) for e in design.errors],
        "VTUNE [V]": [round(v, 2) for v in design.vtunes],
        "gain [dB]": [round(g, 1) for g in design.gains],
        "img [dB]": [round(i, 1) for i in design.imgs],
        # 3つの条件 (周波数の誤差・gain・img) をすべて満たせば OK
        "判定": [
            "OK" if (e <= spec.tolerance_mhz and g >= spec.gain_min_db and i >= spec.img_min_db) else "NG"
            for e, g, i in zip(design.errors, design.gains, design.imgs)
        ],
    })


def style_judgement(table: pd.DataFrame):
    """表の「判定」列を、OK は緑・NG は赤の文字にする (pandas の Styler)。数値は小数2桁で表示する。"""
    # Styler にすると数値の表示が既定の小数6桁になるので、format(precision=2) で2桁にそろえる
    return table.style.format(precision=2).map(
        lambda v: f"color: {theme.OK if v == 'OK' else theme.NG}; font-weight: 600", subset=["判定"])


def tuning_figure(model, design: optimizer.Design) -> go.Figure:
    """VTUNE を動かしたとき fpeak がどう変わるか (同調カーブ) と、選んだ動作点を描く。"""
    lo, hi = cfg.VTUNE_RANGE
    grid = np.arange(lo, hi + 0.025, 0.05)  # VTUNE を 0.05V 刻みで並べる (グラフの横軸)
    # 部品定数は固定したまま、VTUNE だけを変えてサロゲートで予測する
    pred = model.predict([dict(cfg.BASE_PARAMS, **design.parts, VTUNE12=v) for v in grid])

    fig = go.Figure()
    # 要求帯域 (目標の最小〜最大) を薄い青の帯で塗る
    fig.add_hrect(
        y0=min(design.targets_mhz), y1=max(design.targets_mhz),
        fillcolor=theme.ACCENT, opacity=0.10, line_width=0,
        annotation_text=f"要求帯域 {design.required_span_mhz:g}MHz", annotation_position="top left",
    )
    # 同調カーブ (線)
    fig.add_trace(go.Scatter(x=grid, y=pred["fpeak"], mode="lines", name="予測fpeak",
                             line=dict(color=theme.ACCENT, width=3)))
    # 各目標に合わせ込んだ VTUNE の点 (赤い×印)
    fig.add_trace(go.Scatter(
        x=design.vtunes, y=design.freqs_mhz, mode="markers+text",
        name="選定した動作点", marker=dict(size=13, color=theme.NG, symbol="x", line=dict(width=2, color=theme.NG)),
        text=position_labels(len(design.targets_mhz)), textposition="top center",
    ))
    # 目標周波数ごとに横の点線を引く
    for target in design.targets_mhz:
        fig.add_hline(y=target, line_dash="dot", line_color=theme.MUTED)
    fig.update_layout(
        height=380, margin=dict(l=10, r=10, t=40, b=10),
        xaxis_title="VTUNE (T12) [V]",
        yaxis_title="fpeak [MHz]",
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def pareto_figure(candidates: list[optimizer.Design], spec: optimizer.Spec) -> go.Figure:
    """探索で試した全候補を「最小 gain × 最小 img」の散布図にする (右上ほど良い)。"""
    # 仕様を満たす候補 (緑) と満たさない候補 (灰) に分ける
    feasible = [c for c in candidates if c.feasible(spec)]
    infeasible = [c for c in candidates if not c.feasible(spec)]

    fig = go.Figure()
    for name, group, color in [("制約を満たす", feasible, theme.OK), ("制約違反", infeasible, "#94A3B8")]:
        if not group:
            continue  # 1件も無いグループは描かない
        fig.add_trace(go.Scatter(
            x=[c.min_gain for c in group], y=[c.min_img for c in group],
            mode="markers", name=name, marker=dict(color=color, size=8, opacity=0.85, line=dict(width=0)),
            # customdata / hovertemplate: 点にマウスを乗せたときに出す情報 (誤差と部品定数)
            customdata=[[c.max_error, parts_text(c.parts, ".2f")] for c in group],
            hovertemplate="gain %{x:.1f}dB / img %{y:.1f}dB<br>最大誤差 %{customdata[0]:.1f}MHz<br>%{customdata[1]}<extra></extra>",
        ))
    # 仕様の下限を破線で示す (この線より右・上が合格の領域)
    fig.add_vline(x=spec.gain_min_db, line_dash="dash", line_color=theme.MUTED,
                  annotation_text=f"gain下限 {spec.gain_min_db:g}dB")
    fig.add_hline(y=spec.img_min_db, line_dash="dash", line_color=theme.MUTED,
                  annotation_text=f"img下限 {spec.img_min_db:g}dB")
    fig.update_layout(
        height=380, margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="3点での最小 gain [dB]", yaxis_title="3点での最小 img [dB]",
        legend=dict(orientation="h", y=1.12),
    )
    return fig


# ==============================================================================
# 5. 探索の実行と結果の表示
# ==============================================================================

def render_result(result: dict, model) -> None:
    """1回の探索結果 (run_optimization() が返した辞書) を、チャットの吹き出しの中に表示する。"""
    spec: optimizer.Spec = result["spec"]
    final: optimizer.Design = result["final"]  # E12系列に丸めた、最終的に採用する定数
    targets = result["targets"]

    # 条件のまとめ (帯域・仕様・試行回数・条件の出どころ) を1行で出す
    st.markdown(
        f"**帯域**: {min(targets):g} 〜 {max(targets):g} MHz (幅 {max(targets) - min(targets):g}MHz、"
        f"中心 {targets[len(targets) // 2]:g}MHz) ／ "
        f"**仕様**: 誤差 ≤ {spec.tolerance_mhz:g}MHz, gain ≥ {spec.gain_min_db:g}dB, img ≥ {spec.img_min_db:g}dB ／ "
        f"**試行**: {result['n_trials']}回"
    )

    render_ranges(result["auto"])  # どの部品をどの範囲で探したか

    # 結果は2つのタブに分ける: 採用した定数 / 探索の中身
    tab_final, tab_search = st.tabs(["採用定数 (E12系列)", "探索結果"])

    with tab_final:
        if final.feasible(spec):
            st.success(f"**{parts_text(final.parts)}** — 1組の定数で、VTUNEのみで全点が仕様を満たします。")
        else:
            st.error(f"**{parts_text(final.parts)}** — 仕様未達: {', '.join(final.unmet(spec))}")

        # 大きな数字で要点を3つ並べる (metric = 値と補足を目立たせる表示)。
        # metric の delta (補足) は、文字列が「-」で始まると赤↓、それ以外は緑↑になる。
        # 良し悪しを表さない補足は delta_color="off" (灰色・矢印なし) にする
        col1, col2, col3 = st.columns(3)
        # VTUNE を端から端まで動かしたときに動く周波数の幅
        col1.metric("VTUNE可変範囲", f"{final.tuning_span_mhz:.0f} MHz",
                    f"{final.tune_min_mhz:.0f} 〜 {final.tune_max_mhz:.0f} MHz", delta_color="off")
        # その幅で要求帯域をカバーできているか (不足は赤↓)
        col2.metric("要求帯域幅", f"{final.required_span_mhz:g} MHz",
                    "カバー" if final.covers_band else "-カバー不足")
        # 下限 < 中心 < 上限 の順に VTUNE が並んでいるか (逆転していると調整しにくい)
        col3.metric("VTUNE単調性", "OK" if final.vtune_monotonic else "逆転あり",
                    " < ".join(f"{v:.2f}V" for v in final.vtunes),
                    delta_color="normal" if final.vtune_monotonic else "inverse")

        st.dataframe(style_judgement(design_table(final, spec)), hide_index=True, width="stretch")
        # key: 同じ種類のグラフが履歴に何個も並ぶので、結果ごとに別の名前を付けて区別する
        st.plotly_chart(tuning_figure(model, final), width="stretch",
                        key=f"tune_{result['id']}")

    with tab_search:
        best: optimizer.Design = result["best"]  # 丸める前 (連続値) の最良解
        space = ", ".join(f"{ref} ∈ [{lo:g}, {hi:g}]" for ref, (lo, hi) in result["search_space"].items())
        st.caption(f"探索範囲: {space} ／ 制約を満たす解 {result['n_feasible']} 件 / 全{result['n_trials']}試行")
        st.markdown(f"**連続値での最良解**: {parts_text(best.parts, '.3f')}")
        st.dataframe(style_judgement(design_table(best, spec)), hide_index=True, width="stretch")
        st.plotly_chart(pareto_figure(result["candidates"], spec), width="stretch",
                        key=f"pareto_{result['id']}")


def shap_section(model) -> None:
    """探索する部品を人が選ぶときの基準として、SHAP寄与率の表を表示する (importance.select_parts と同じ並び)。"""
    sel = model.selection  # 初期値の選定 (SHAP の上位 cfg.SHAP_TOP_K 部品)
    table = sel.table  # 行=部品。fpeak/gain/img の寄与率、上位k入り回数、平均寄与率 (選定の順に並んでいる)
    view = pd.DataFrame({
        "部品": table.index,
        "初期値": ["✓" if ref in sel.parts else "" for ref in table.index],
        **{f"{t} 寄与率 [%]": (table[t] * 100).round(1).to_numpy() for t in cfg.TARGETS},
        f"上位{sel.k}に入った数": table["topk_count"].to_numpy(),
        "平均寄与率 [%]": (table["score"] * 100).round(1).to_numpy(),
    })
    st.markdown("**部品を選ぶ基準: SHAP寄与率** (各性能の予測に、その部品がどれだけ効いているか。性能ごとに合計100%)")
    max_score = float(view["平均寄与率 [%]"].max()) or 1.0
    st.dataframe(
        view, hide_index=True, width="stretch", height=250,
        column_config={"平均寄与率 [%]": st.column_config.ProgressColumn(
            "平均寄与率 [%]", format="%.1f", min_value=0.0, max_value=max_score)},
    )
    st.caption(f"並びは初期値の選び方と同じ: 3つの性能のうち上位{sel.k}に入った数が多い順、同数なら平均寄与率の大きい順。"
               "寄与率はサロゲートの学習時に単一部品スイープのデータで計算した値で、部品の値を動かしたときの効きやすさの目安。")
    st.warning("狭域マルチスイープで同時に振ったのは L2・C6・C4、L2・C6・C5、L2・C6・C12 の3組で、"
               "振った幅は公称値 ±0.3 だけです。それより離れた値の組み合わせは、初期値の3部品でも学習データの外 (外挿) です。"
               "ほかの部品を足す・入れ替えると、予測の確からしさはさらに分かりません (1_プロジェクト概要.md §1)。")


def ranges_text(ranges: dict[str, tuple[float, float]]) -> str:
    """探索範囲を「C5 ∈ [1, 5] pF, L2 ∈ [10, 20] nH」のような文字列にする。"""
    return ", ".join(f"{ref} ∈ [{lo:g}, {hi:g}] {cfg.unit_of(ref)}" for ref, (lo, hi) in ranges.items())


def render_ranges(auto: search_range.RangeResult) -> None:
    """採用した探索範囲と、その決め方 (サロゲートでの走査の起点) を表示する。"""
    st.markdown("**探索範囲**: 自動範囲 (サロゲートで1部品ずつ走査)")
    st.caption(f"採用した探索範囲: {ranges_text(auto.ranges)}")
    anchor = ", ".join(f"{ref}={v:.3g}" for ref, v in auto.anchor.items())
    with st.expander("探索範囲の決め方"):  # expander = クリックで開く折りたたみ
        st.markdown(f"起点 {anchor} の前後で、違反量 (仕様に足りない量) が起点 + {cfg.AUTO_RANGE_DELTA:g} 以内の区間を"
                    f"部品ごとの範囲にしました。起点での違反量は {auto.anchor_violation:.2f} です (0 なら起点だけで仕様を満たす)。")


def run_optimization(model, instruction, auto: search_range.RangeResult) -> dict:
    """自動範囲の中で Optuna の探索を行い、E12系列に丸めて、表示に必要なものを辞書にまとめて返す。"""
    spec = make_spec(instruction)
    # st.status: 処理の途中経過を書き足していける枠。終わったら「完了」にして閉じる
    with st.status("Optunaで定数を探索しています", expanded=True) as status:
        status.write(f"{ranges_text(auto.ranges)} を同時に探索 ({instruction.n_trials} trials)")
        # 手順1: 連続値 (半端な値も許す) で、仕様を満たす部品定数を探す
        result = optimizer.optimize(
            model, instruction.targets_mhz, spec,
            parts=list(auto.ranges), n_trials=instruction.n_trials,
            ranges=auto.ranges,
        )
        status.write(f"→ 制約を満たす解 {result.n_feasible} 件。E12系列に置き換えてVTUNEを再調整中")
        # 手順2: 見つけた最良解を、実際に買える値 (E12系列) に丸め、VTUNE を合わせ直す
        final = optimizer.finalize(model, result.best, spec)
        status.update(label="探索が完了しました", state="complete", expanded=False)

    # 表示に使う情報をまとめてチャット履歴に保存する (画面を描き直しても、この辞書から何度でも描ける)
    return {
        "id": len(st.session_state.design_messages),  # グラフの key を結果ごとに変えるための番号
        "targets": instruction.targets_mhz,
        "n_trials": instruction.n_trials,
        "spec": spec,
        "model": model,  # 再構築した後も、過去の結果のグラフは探索に使ったモデルで描く
        "search_space": result.search_space,
        "auto": auto,  # 自動範囲 (範囲と起点)
        "n_feasible": result.n_feasible,
        "candidates": result.candidates,  # 試した全候補 (散布図用)
        "best": result.best,  # 連続値での最良解
        "final": final,  # E12系列に丸めた採用定数
    }


def headline_of(result: dict) -> str:
    """探索結果を、チャットの返事として1〜2文にまとめる。"""
    final: optimizer.Design = result["final"]
    spec: optimizer.Spec = result["spec"]
    if final.feasible(spec):
        return (
            f"{parts_text(final.parts)} を提案します。"
            f"VTUNE {' / '.join(f'{v:.2f}V' for v in final.vtunes)} で"
            f"{min(final.targets_mhz):g}〜{max(final.targets_mhz):g}MHzをカバーし、"
            f"gain {final.min_gain:.1f}dB以上、img {final.min_img:.1f}dB以上です。"
        )
    # 仕様を満たせなかったときは、どの項目が足りないかを伝える
    return (
        f"{parts_text(final.parts)} が最良でしたが、{', '.join(final.unmet(spec))}が仕様に届きません。"
        f"(最大誤差 {final.max_error:.1f}MHz、gain {final.min_gain:.1f}dB以上、img {final.min_img:.1f}dB以上)"
    )


# ==============================================================================
# 6. チャットのメッセージ表示と、Dify への問い合わせ
# ==============================================================================
# チャットの履歴は session_state のリストに、1発言 = 1つの辞書で入れる。
#   {"role": "user" か "assistant", "content": 本文,
#    (あれば) "result": 探索結果, "knowledge": ナレッジの回答, "error": Dify の生の応答}
# 画面を描き直すたびに、このリストを先頭から表示し直す。

def send_to_knowledge(question: str) -> bool:
    """質問を熟練者ナレッジに送り、回答を熟練者ナレッジタブの履歴に追加する。成功したら True。"""
    st.session_state.knowledge_messages.append({"role": "user", "content": question})
    try:
        with st.spinner("経験カードを探しています…"):
            # conversation_id を渡すと、Dify 側で前の会話の続きとして扱われる
            answer = client.ask_knowledge(question, st.session_state.knowledge_conversation_id)
    except DifyError as exc:
        # Dify に届かない・エラーが返った: 理由を履歴に残す
        st.session_state.knowledge_messages.append(
            {"role": "assistant", "content": f"{exc}。Dify が起動しているか確かめてください。",
             "error": exc.reply})
        check_dify_keys.clear()  # 次の描画で接続を確かめ直す
        return False
    if answer.conversation_id:
        st.session_state.knowledge_conversation_id = answer.conversation_id  # 次の質問で続きにするため覚える
    st.session_state.knowledge_messages.append(
        {"role": "assistant", "content": answer.message, "knowledge": answer})
    return True


EXPERT_HINT = "機種名 (RX-400 など)・メーカー名・部品名・症状を入れて聞き直してください。"
PART_HINT = "部品名 (L2 など) と性能 (fpeak・gain・img) を入れて聞き直してください。"
# カードの見出し行「## [EXP-01] タイトル」「## [PART-L2] 部品傾向: L2 …」
CARD_TITLE_RE = re.compile(r"^#+\s*\[([^\]]+)\]\s*(.*)$", re.MULTILINE)
# 「- 起きたこと: …」(経験カード) や「仕様を満たす値: …」(部品傾向カードの図の説明の1文) の形の行
CARD_ITEM_RE = re.compile(r"^(?:-\s*)?([^:：\n。]{1,30}?)\s*[:：]\s*(.+)$")
IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")  # Markdown の画像 ![説明](パス)
# 要約の最後の「根拠カード: …」の行 (LLM が「根拠: …」「**根拠カード**: …」と書くこともある)
CITED_LINE_RE = re.compile(r"\n*^\s*\**(?:根拠|根拠カード|参照カード)\**\s*[:：]\s*\**\s*\[?(?:EXP|PART)-.*$", re.MULTILINE)
# カードの下端に小さく出す項目と、タグとして出す項目 (「対象」は見出しの下に出す)
CARD_FOOT_KEYS = ("提供者・時期", "元資料")
CARD_TAG_KEYS = ("タグ", "キーワード")
DOC_TITLES = {"部品傾向カード", "経験カード"}  # カードを登録した文書の見出し (カードの本文ではない)


def summary_text(message: str) -> str:
    """要約の文章から、最後の「根拠カード: XXX-xx, …」の行を除く (根拠は下のカードで示すので重ねない)。"""
    return CITED_LINE_RE.sub("", message).strip()


def card_lines(text: str) -> list[str]:
    """カードの本文を表示する行に分ける。部品傾向カードの図は画面から参照できないので、
    図の説明文 (alt) を本文にし、「図: 」を除いて1文ずつの行にする。"""
    lines = []
    for line in text.splitlines():
        line = line.strip()
        # 空行と、文書の見出し (「# 部品傾向カード」。Dify の分割で「#」が落ちることもある) は出さない
        if not line or line.startswith("#") or line in DOC_TITLES:
            continue
        if image := IMAGE_RE.fullmatch(line):
            alt = re.sub(r"^図\s*[:：]\s*", "", image.group(1))
            lines += [f"{sentence}。" for sentence in alt.split("。") if sentence.strip()]
        else:
            lines.append(IMAGE_RE.sub(r"\1", line))
    return lines


def evidence_card(card: dict, label: str) -> dict:
    """カード (経験カード・部品傾向カード) の原文を、theme.evidence_cards() で描く形 (見出し・バッジ・項目) に分ける。
    文言は原文のまま。「項目: 内容」の形の行は項目名つきで、それ以外の行は全幅で、原文の順に並べる。"""
    text = card["text"]
    match = CARD_TITLE_RE.search(text)
    title = match.group(2).strip() if match else ""
    if match:
        text = text[:match.start()] + text[match.end():]
    entries: list[tuple[str, str]] = []
    for line in card_lines(text):
        if found := CARD_ITEM_RE.match(line):
            entries.append((found.group(1).strip(), found.group(2).strip().removesuffix("。")))
        else:
            entries.append(("", line.removeprefix("- ")))
    fields = dict(entries)
    tags = [t.strip() for k in CARD_TAG_KEYS for t in re.split(r"[,、]", fields.get(k, "")) if t.strip()]
    special = {"対象", "カテゴリ", "確度", *CARD_FOOT_KEYS, *CARD_TAG_KEYS}
    rows = [(k, v) for k, v in entries if k not in special]
    foot = [(k, fields[k]) for k in CARD_FOOT_KEYS if k in fields]
    if card["document"]:
        foot.append(("登録ドキュメント", card["document"]))
    return {"id": card["id"], "label": label, "title": title, "subtitle": fields.get("対象", ""),
            "category": fields.get("カテゴリ", ""), "certainty": fields.get("確度", ""),
            "rows": rows, "foot": foot, "tags": tags}


def render_card_answer(message: dict, kind: str, hint: str) -> None:
    """カードを根拠にした回答 (熟練者ナレッジ・設計タブの質問) を描く: 要約の文章の下に、
    根拠 (確認できないときは関連) のカードの原文をカードで並べる。根拠を確認できない回答は要約を出さない。"""
    answer: KnowledgeAnswer = message["knowledge"]
    if not answer.found:
        st.markdown(message["content"])
        st.caption(f"該当する{kind}はありませんでした。{hint}")
        return
    if answer.grounded:
        st.markdown("**要約**\n\n" + summary_text(message["content"]))
        label = "根拠"
        st.caption(f"根拠の{kind} {len(answer.evidence)}枚 (要約の各項目の末尾の ID と対応)")
    else:
        # 根拠を確認できなかった (ハルシネーションの恐れ): 要約は出さず、関連するカードの原文だけを並べる
        st.markdown(message["content"])
        label = "関連"
        st.caption(f"関連する{kind}: {len(answer.evidence)}枚。見つからなければ、{hint}")
    theme.evidence_cards([evidence_card(card, label) for card in answer.evidence])


def render_design_message(index: int, message: dict) -> None:
    """設計タブのチャット履歴の1発言を表示する。付いている情報 (エラー・探索結果・回答) も一緒に出す。"""
    with st.chat_message(message["role"], avatar=theme.avatar(message["role"])):  # 吹き出し (user / assistant でアイコンが変わる)
        if message.get("knowledge"):
            render_card_answer(message, "部品傾向カード", PART_HINT)  # 要約 + 根拠カード
        else:
            st.markdown(message["content"])
        if message.get("error"):
            with st.expander("Difyからの応答 / エラー"):
                st.text(message["error"])
        if message.get("result"):
            render_result(message["result"], message["result"]["model"])


def field_note(instruction: Instruction, key: str) -> str:
    """確認の要約の項目名の後ろに付ける注記。既定値を使った項目・今回の発話で変わった項目を示す。"""
    if key in instruction.defaulted:
        return " (指定なし → 既定値)"
    if key in instruction.updated:
        return " (今回変更)"
    return ""


def condition_summary(pending: Instruction) -> str:
    """確認用の要約 (1項目1行の箇条書き)。既定値を使った項目・今回変わった項目には印を付ける。"""
    def item(label: str, value: str, key: str) -> str:
        return f"{label} {value}{field_note(pending, key)}"
    low, high = pending.targets_mhz[0], pending.targets_mhz[2]  # 下限・上限 (中心と帯域幅から換算済み)
    return "\n".join("- " + line for line in [
        f"周波数 {low:g}MHz〜{high:g}MHz",
        item("ゲイン", f"{pending.gain_min_db:g}dB以上", "gain_min_db"),
        item("イメージ", f"{pending.img_min_db:g}dB以上", "img_min_db"),
        item("許容誤差", f"{pending.tolerance_mhz:g}MHz", "tolerance_mhz"),
        item("試行回数", f"{pending.n_trials}回", "n_trials"),
    ])


def search_settings(model) -> list[str]:
    """「探索の設定」(SHAP寄与率の表と、探索する部品の選択)。選んだ部品のリストを返す。"""
    with st.expander("探索の設定"):
        shap_section(model)
        parts = st.multiselect(
            "探索する部品 (初期値はSHAPの上位3部品)",
            options=list(cfg.SEARCH_RANGE),
            # 初期値は、周波数などへの影響が大きい (SHAP の値が大きい) 上位3部品
            default=model.select_parts(cfg.SHAP_TOP_K).parts,
            key="search_parts",  # 確認の要約が出し直されても、選んだ部品を引き継ぐ
            help="選んだ部品の探索範囲は、サロゲートで1部品ずつ走査して自動で決めます (自動範囲)。",
        )
        st.caption(f"VTUNE可変範囲: {cfg.VTUNE_RANGE[0]:g} 〜 {cfg.VTUNE_RANGE[1]:g} V")
    return parts


def confirm_and_search(pending: Instruction) -> None:
    """Dify がそろえた条件を要約で見せ、「この条件で探索」を押したら探索する (条件の変更はチャットで行う)。"""
    with st.chat_message("assistant", avatar=theme.AVATAR_ASSISTANT):
        # 要約の下に「探索の設定」を置き、選んだ部品を要約の最後の行に出す (expander を先に描くと
        # 要約の上に出てしまうので、要約は空の枠 (st.empty) を先に置いて後から書き込む)
        summary = st.empty()
        parts = search_settings(model)
        summary.markdown("**探索する条件の確認**\n\n" + condition_summary(pending)
                         + f"\n- 探索する部品 {', '.join(parts) if parts else '(未選択)'}")
        st.caption("条件を変えたいときは、チャットに「帯域だけ80MHzに」のように入力してください。")
        if outside := [p for p in parts if p not in COSWEPT_PARTS]:
            st.warning(f"{', '.join(outside)} を加えた組み合わせは、初期値の L2・C6・C4 の組から外れます。"
                       "予測は外挿になり、確からしさは分かりません。")
        n = st.session_state.pending_id  # 新しい条件が出るたびに増える番号 (ボタンの key を変えるため)
        run_col, cancel_col = st.columns(2)
        run = run_col.button("この条件で探索", type="primary", width="stretch", key=f"run_{n}")
        cancel = cancel_col.button("取り消す", width="stretch", key=f"cancel_{n}")

        if cancel:
            st.session_state.pending = None  # 確認待ちの条件を捨てる
            st.session_state.design_messages.append(
                {"role": "assistant", "content": "探索を取り消しました。条件を文章で直すか、新しい条件を入力してください。"})
            st.rerun()
        if not run:
            return  # まだボタンが押されていない: 要約を出したまま待つ
        if not parts:
            st.warning("「探索の設定」で探索する部品を1つ以上選んでください。")
            return
        instruction = pending
        # 手順1: 「探索の設定」で選んだ部品を、サロゲートで1部品ずつ動かして探索範囲を決める (LLM は使わない)
        with st.spinner("サロゲートで1部品ずつ走査して探索範囲を決めています"):
            auto = cached_auto_ranges(model, parts, instruction.targets_mhz, make_spec(instruction))
        # 手順2: その範囲で Optuna の探索を行う
        result = run_optimization(model, instruction, auto)

    # 確認待ちを終わらせ、結果をチャット履歴に追加して描き直す
    st.session_state.pending = None
    st.session_state.design_messages.append({"role": "assistant", "content": headline_of(result), "result": result})
    st.rerun()


def reset_design() -> None:
    """設計タブの履歴と Dify の会話 ID・確認待ちの条件を消して、最初からやり直せる状態にする。"""
    st.session_state.design_messages = []
    st.session_state.conversation_id = ""
    st.session_state.pending = None


def handle_design_prompt(prompt: str) -> None:
    """設計タブの発話を設計チャットフローに送り、action ごとに履歴・確認待ちの条件を更新する。"""
    # Dify の返事は次の3種類のどれか (dify_client.py が型で区別して返す)
    #   Clarification: 必須の条件が足りないので聞き返す (action: clarify)
    #   Reply:         質問への回答・熟練者ナレッジタブへの案内 (action: chat / knowledge)
    #   Instruction:   設計条件がそろった (action: optimize) → 確認の要約へ
    messages = st.session_state.design_messages
    messages.append({"role": "user", "content": prompt})
    try:
        with st.spinner("条件を読み取っています…"):
            reply = client.extract(prompt, st.session_state.conversation_id)
    except DifyError as exc:
        # Dify が使えないときは探索しない (正規表現での抽出などには切り替えない方針)
        messages.append({"role": "assistant", "error": exc.reply,
                         "content": f"{exc}。探索は行いません。Dify が起動しているか確かめてください。"})
        check_dify_keys.clear()  # 次の描画で接続を確かめ直し、問題があれば画面に出す
        return
    if reply.conversation_id:
        # Dify は会話ごとに条件を覚えている (会話変数 spec_json)。続きの発話で「帯域だけ80MHzに」と
        # 差分だけ言えるように、会話の ID を覚えて次回も渡す
        st.session_state.conversation_id = reply.conversation_id

    if isinstance(reply, Clarification):
        # 必須の条件が足りない: Dify の聞き返しを見せて次の入力を待つ (探索しない)
        st.session_state.pending = None
        messages.append({"role": "assistant", "content": reply.message})
    elif isinstance(reply, Reply):
        # 質問への回答・熟練者ナレッジへの案内 (探索しない。確認待ちの条件はそのまま残す)
        message = {"role": "assistant", "content": reply.message or "(回答が空でした)"}
        if reply.action == "knowledge":
            # 案内文は画面側で固定する (インポート済みの古い定義の案内文には、削除したボタンの説明がある)
            message["content"] = KNOWLEDGE_GUIDE
        elif reply.answer is not None:
            message["knowledge"] = reply.answer  # 部品傾向カードの根拠を一緒に表示する
        messages.append(message)
    else:
        # 条件がそろった: すぐには探索せず、条件の要約と探索ボタンを出す
        st.session_state.pending = reply  # これが入っている間、画面に確認の要約と探索ボタンが出る
        st.session_state.pending_id += 1  # 新しいフォームとして出す (前回の入力値を引き継がない)
        if reply.reply:  # 挨拶 (最初の発話だけ)。無いときは吹き出しを出さず、確認欄だけを出す
            messages.append({"role": "assistant", "content": reply.reply})


# ==============================================================================
# 7. 画面の組み立て (ここから下が、操作のたびに上から順に実行される本体)
# ==============================================================================

theme.header("SURROGATE × OPTUNA × DIFY", "自動設計補助チャット",
             "作りたい回路と条件をチャットで伝えると、部品定数を自動で探します。")

# session_state の初期値。初めて開いたときだけ入れ、2回目以降の実行では今の値をそのまま使う
#   design_messages:           設計タブのチャット履歴
#   conversation_id:           設計の Dify の会話 ID (続きの会話にするため)
#   pending:                   確認の要約に出している設計条件 (無ければ None)
#   pending_id:                確認の要約の通し番号
#   knowledge_messages:        熟練者ナレッジタブのチャット履歴
#   knowledge_conversation_id: 熟練者ナレッジの Dify の会話 ID
for key, default in (("design_messages", []), ("conversation_id", ""), ("pending", None), ("pending_id", 0),
                     ("knowledge_messages", []), ("knowledge_conversation_id", "")):
    if key not in st.session_state:
        st.session_state[key] = default

# --- 画面は左の本体 (タブ) と右の補助欄 (ボタン2つ) に分ける ---
main, side = st.columns([4, 1])

# --- 補助欄の上: モデルの構築ボタンと、モデルの読み込み ---
with side:
    with st.container(border=True):
        build_button()
model, model_error = load_surrogate()  # モデルが無ければ model は None
if model_error:
    st.error(f"保存されたサロゲートモデルを読み込めません。「サロゲートモデルを構築」を押してください。\n\n- {model_error}")

# --- Dify の API キーを確かめる ---
client = DifyClient()  # 引数なしなら .env の値を使う (上の関数の中でもこの client を使う)
key_problems = check_dify_keys(client.api_base, client.api_key,
                               client.knowledge_api_key, client.knowledge_api_base)
# 設計に必要なのは、設計チャットフロー (DIFY_API_KEY) だけ
dify_ready = not key_problems["DIFY_API_KEY"]
# 熟練者ナレッジタブだけが使うキー
knowledge_ready = not key_problems["DIFY_KNOWLEDGE_API_KEY"]

# --- 補助欄の下: 特性グラフのボタンと、ナレッジ登録の失敗の表示 ---
with side:
    with st.container(border=True):
        sensitivity_graph_section()
render_sync_error()
with main:
    tab_design, tab_knowledge = st.tabs(["設計", "熟練者ナレッジ"])

    # --- 設計タブ ---
    with tab_design:
        st.info("設計したい回路名を入力 (このプロトタイプは「BPF」のみ対応)")
        if not dify_ready:
            # キーを確認できない: 理由を出し、入力欄は下で無効にする
            st.error("設計の Dify のAPIキーを確認できないため、探索に進めません。"
                     "`.env` に `DIFY_API_KEY` を設定してアプリを再起動し、"
                     "下の「接続を再確認」を押してください (手順は README.md の「セットアップ手順」)。\n\n"
                     f"- {key_problems['DIFY_API_KEY']}")
            recheck_button("recheck_design")

        # 設計を進められるのは、Dify のキーを確認できて、モデルもあるときだけ
        design_ready = dify_ready and model is not None
        if model is None:
            st.warning("設計を始めるには、右上のボタンでサロゲートモデルを構築してください。")

        # これまでのチャット履歴を全部表示する
        for index, message in enumerate(st.session_state.design_messages):
            render_design_message(index, message)
        # 確認待ちの条件があれば、履歴の下に確認の要約と「探索の設定」を出す
        if st.session_state.pending is not None and design_ready:
            confirm_and_search(st.session_state.pending)

        # 探索が終わって結果のグラフを出したら、入力欄は消して「もう一度設計する」を出す
        finished = any(m.get("result") for m in st.session_state.design_messages)
        if finished:
            if st.button("もう一度設計する", type="primary", key="design_again"):
                reset_design()
                st.rerun()
        else:
            # 履歴があるときだけ、入力欄のすぐ上にリセットボタンを出す (熟練者ナレッジタブと同じ位置。
            # 探索後は「もう一度設計する」が同じ働きをするので出さない)
            if st.session_state.design_messages and st.button("設計の会話をリセット", key="design_reset"):
                reset_design()
                st.rerun()
            # 履歴が空のときは、入力例をボタンで出す (押すとそのまま設計チャットフローに送る)
            if not st.session_state.design_messages:
                st.caption("入力例 (押すと送信します)")
                example_cols = st.columns(2)
                for i, example in enumerate(DESIGN_EXAMPLES):
                    if example_cols[i % 2].button(example, key=f"design_example_{i}",
                                                  disabled=not design_ready, width="stretch"):
                        handle_design_prompt(example)
                        st.rerun()
            # 入力欄は会話の一番下に置く (会話が続いても、入力のために上へ戻らなくてよい)。
            # 「:=」は、入力された文字を prompt に入れつつ、空でなければ中に進む書き方
            if prompt := st.chat_input("チャット形式で入力", disabled=not design_ready, key="design_input"):
                handle_design_prompt(prompt)
                st.rerun()  # 履歴に追加した発言と返事を画面に出すため、描き直す

    # --- 熟練者ナレッジタブ ---
    with tab_knowledge:
        st.info("機種・メーカー部品・市場クレームの事例を、登録した経験カード (EXP-xx) から答えます。"
                "機種名・メーカー名・部品名・症状を入れると見つかりやすくなります。")
        with st.expander("回答のしかた"):
            st.markdown("- 設計とは別の Dify アプリです\n"
                        "- 検索するのは Dify に登録したカードだけで、Web検索はしません\n"
                        "- 回答は要約で、その下に根拠の経験カードの原文をカードで並べます。根拠を確認できない回答は表示しません\n"
                        "- 部品定数の数値は設計タブの探索で確かめてください")
        if not knowledge_ready:
            st.error("熟練者ナレッジの Dify のAPIキーを確認できません。`.env` に `DIFY_KNOWLEDGE_API_KEY` "
                     "(必要なら `DIFY_KNOWLEDGE_API_BASE`) を設定してください (手順は 3_Dify構成.md §2.3)。\n\n"
                     f"- {key_problems['DIFY_KNOWLEDGE_API_KEY']}")
            recheck_button("recheck_knowledge")
        # これまでの質問と回答を全部表示する
        for message in st.session_state.knowledge_messages:
            with st.chat_message(message["role"], avatar=theme.avatar(message["role"])):
                if message.get("knowledge"):
                    render_card_answer(message, "経験カード", EXPERT_HINT)  # 要約 + 根拠カード
                else:
                    st.markdown(message["content"])
                if message.get("error"):
                    with st.expander("Difyからの応答 / エラー"):
                        st.text(message["error"])
        # 履歴が空のときは、入力例をボタンで出す (押すとそのまま質問を送る)
        if not st.session_state.knowledge_messages:
            st.caption("入力例 (押すと質問します)")
            example_cols = st.columns(2)
            for i, example in enumerate(KNOWLEDGE_EXAMPLES):
                if example_cols[i % 2].button(example, key=f"knowledge_example_{i}",
                                              disabled=not knowledge_ready, width="stretch"):
                    send_to_knowledge(example)
                    st.rerun()
        # 履歴があるときだけリセットボタンを出す
        if st.session_state.knowledge_messages and st.button("経験の会話をリセット"):
            st.session_state.knowledge_messages = []
            st.session_state.knowledge_conversation_id = ""
            st.rerun()
        if question := st.chat_input("チャット形式で入力", disabled=not knowledge_ready, key="knowledge_input"):
            send_to_knowledge(question)
            st.rerun()

