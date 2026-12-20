"""画面の見た目 (ライトテーマ) をまとめたファイル。

- apply(): 全体の CSS を注入し、Plotly のグラフの既定の見た目 (テンプレート) を切り替える
- header(): 画面上部のタイトル部分を描く
- 色の定数 (ACCENT など): グラフの色もここから取り、画面全体で配色をそろえる

Streamlit の標準テーマ (.streamlit/config.toml) の上に、CSS で余白・枠・文字を整えている。
"""
import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BG = "#FFFFFF"        # 背景
PANEL = "#F8FAFC"     # カード・入力欄の背景
BORDER = "#E2E8F0"    # 枠線
TEXT = "#0F172A"      # 本文
MUTED = "#64748B"     # 補足の文字
ACCENT = "#0891B2"    # 主役の色 (シアン)
ACCENT2 = "#7C3AED"   # 副の色 (紫)
OK = "#059669"        # 成功・制約を満たす
NG = "#DC2626"        # 失敗・制約違反・選定点
GRID = "#E8EDF3"      # グラフの格子線
ACCENT_SOFT = "rgba(8,145,178,.10)"  # シアンの淡い地 (ホバー・選択)
ACCENT_RING = "rgba(8,145,178,.18)"  # フォーカス・ホバーのリング
GRADIENT = f"linear-gradient(135deg, {ACCENT} 0%, #0EA5E9 45%, {ACCENT2} 100%)"  # 主役のグラデーション

# チャットの吹き出しのアイコン (Material Symbols)
AVATAR_ASSISTANT = ":material/memory:"
AVATAR_USER = ":material/person:"

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Sans+JP:wght@400;500;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, .stApp, .stMarkdown, button, input, textarea {{
    font-family: 'Inter', 'Noto Sans JP', system-ui, sans-serif;
}}
/* 矢印などのアイコンはアイコン用フォントのまま (上の指定で崩れて「探索の設定」に文字が重なるのを防ぐ) */
[data-testid="stIconMaterial"], span[class*="material-icons"], span[class*="material-symbols"] {{
    font-family: 'Material Symbols Rounded', 'Material Icons' !important;
}}
code, pre, [data-testid="stMetricValue"] {{ font-family: 'JetBrains Mono', ui-monospace, monospace; }}
::selection {{ background: rgba(8,145,178,.20); }}

/* 背景: 上からうっすら広がるシアンと紫の光 + 上部だけに見える回路基板風のドット */
.stApp {{
    background:
        radial-gradient(900px 380px at 15% -140px, rgba(8,145,178,.10), transparent 70%),
        radial-gradient(800px 360px at 90% -160px, rgba(124,58,237,.07), transparent 70%),
        {BG};
}}
.stApp::before {{
    content: ""; position: fixed; inset: 0 0 auto 0; height: 420px; pointer-events: none; z-index: 0;
    background-image: radial-gradient(rgba(15,23,42,.09) 1px, transparent 1.2px);
    background-size: 22px 22px;
    -webkit-mask-image: linear-gradient(to bottom, #000 0%, transparent 100%);
    mask-image: linear-gradient(to bottom, #000 0%, transparent 100%);
}}
.block-container {{ max-width: 1240px; padding-top: 2.2rem; padding-bottom: 6rem; position: relative; z-index: 1; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* スクロールバー */
::-webkit-scrollbar {{ width: 10px; height: 10px; }}
::-webkit-scrollbar-thumb {{ background: #CBD5E1; border-radius: 999px; border: 3px solid transparent; background-clip: content-box; }}
::-webkit-scrollbar-thumb:hover {{ background: {ACCENT}; background-clip: content-box; }}

/* ヘッダー */
.hero {{ margin: 0 0 1.6rem 0; animation: rise .5s ease both; }}
.hero .tag {{
    display: inline-flex; align-items: center; gap: .45rem;
    font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: .7rem; letter-spacing: .16em; font-weight: 600;
    color: {ACCENT}; border: 1px solid rgba(8,145,178,.30); background: rgba(255,255,255,.75);
    padding: .22rem .7rem; border-radius: 999px; margin-bottom: .8rem;
    box-shadow: 0 1px 2px rgba(15,23,42,.04);
}}
.hero .tag::before {{
    content: ""; width: 6px; height: 6px; border-radius: 50%; background: {GRADIENT};
    box-shadow: 0 0 0 3px {ACCENT_SOFT};
}}
.hero h1 {{
    display: inline-block; font-size: 2.5rem; font-weight: 800; letter-spacing: -.03em; line-height: 1.15; margin: 0; padding: 0;
    background: linear-gradient(90deg, {TEXT} 0%, #155E75 45%, {ACCENT} 70%, {ACCENT2} 100%);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}}
.hero .bar {{ display: block; width: 72px; height: 3px; border-radius: 3px; background: {GRADIENT}; margin: .8rem 0 .2rem 0; }}
.hero p {{ color: {MUTED}; margin: .55rem 0 0 0; font-size: .95rem; }}

/* 枠付きのコンテナ (st.container(border=True)、操作パネル) をガラス風のカードに。上辺に細いグラデーションの線。
   Streamlit 1.65 では枠付きのコンテナは stLayoutWrapper の直下の stVerticalBlock になる。
   ダイアログの中身なども同じ形なので、右の補助欄 (構築ボタンがある列) の中だけに限る */
[data-testid="stHorizontalBlock"]:has(.st-key-build_surrogate) > [data-testid="stColumn"]:last-child [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {{
    position: relative; overflow: hidden;
    background: rgba(255,255,255,.78); -webkit-backdrop-filter: blur(10px); backdrop-filter: blur(10px);
    border: 1px solid {BORDER} !important; border-radius: 16px;
    box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px -8px rgba(15,23,42,.10);
    transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease;
}}
[data-testid="stHorizontalBlock"]:has(.st-key-build_surrogate) > [data-testid="stColumn"]:last-child [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"]::before {{
    content: ""; position: absolute; inset: 0 0 auto 0; height: 2px; background: {GRADIENT}; opacity: .85;
}}
[data-testid="stHorizontalBlock"]:has(.st-key-build_surrogate) > [data-testid="stColumn"]:last-child [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"]:hover {{
    transform: translateY(-2px); border-color: rgba(8,145,178,.30) !important;
    box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 14px 32px -10px rgba(8,145,178,.22);
}}

/* 右の補助欄 (サロゲートモデルの構築ボタンがある列) は、会話が長くても見えるように追従させる */
[data-testid="stHorizontalBlock"]:has(.st-key-build_surrogate) > [data-testid="stColumn"]:last-child {{
    position: sticky; top: 3.6rem; align-self: flex-start;
}}

/* ボタン */
.stButton > button {{
    position: relative; overflow: hidden;
    border-radius: 11px; border: 1px solid {BORDER}; background: #FFFFFF; color: {TEXT};
    font-weight: 600; box-shadow: 0 1px 2px rgba(15,23,42,.05);
    transition: transform .15s ease, box-shadow .15s ease, border-color .15s ease, color .15s ease;
}}
.stButton > button:hover:not(:disabled) {{
    border-color: {ACCENT}; color: {ACCENT}; transform: translateY(-1px);
    box-shadow: 0 0 0 3px {ACCENT_RING}, 0 6px 14px -6px rgba(8,145,178,.35);
}}
.stButton > button:active:not(:disabled) {{ transform: translateY(0); }}
.stButton > button[kind="primary"] {{
    background: {GRADIENT}; background-size: 160% 160%; border: none; color: #FFFFFF;
    box-shadow: 0 6px 18px -6px rgba(8,145,178,.55), inset 0 1px 0 rgba(255,255,255,.25);
}}
.stButton > button[kind="primary"]:hover:not(:disabled) {{
    color: #FFFFFF; background-position: 100% 50%;
    box-shadow: 0 0 0 3px {ACCENT_RING}, 0 10px 24px -8px rgba(124,58,237,.50);
}}
/* primary ボタンのホバーで光沢が横切る */
.stButton > button[kind="primary"]::after {{
    content: ""; position: absolute; top: 0; left: -60%; width: 40%; height: 100%;
    background: linear-gradient(100deg, transparent, rgba(255,255,255,.35), transparent);
    transform: skewX(-20deg); transition: left .6s ease;
}}
.stButton > button[kind="primary"]:hover:not(:disabled)::after {{ left: 130%; }}
.stButton > button:disabled {{ opacity: .4; }}

/* 入力例のボタンは点線枠のチップ風 */
[class*="st-key-design_example_"] .stButton > button,
[class*="st-key-knowledge_example_"] .stButton > button {{
    border: 1px dashed rgba(8,145,178,.45); background: rgba(255,255,255,.7); color: #155E75;
    font-weight: 500; text-align: left; justify-content: flex-start;
}}
[class*="st-key-design_example_"] .stButton > button:hover:not(:disabled),
[class*="st-key-knowledge_example_"] .stButton > button:hover:not(:disabled) {{
    border-style: solid; background: {ACCENT_SOFT};
}}

/* タブはセグメント (ピル) 型 (Streamlit 1.65 のタブは react-aria。選択中の下線 SelectionIndicator は消す) */
[data-testid="stTabs"] [role="tablist"] {{
    gap: .25rem; background: #F1F5F9; border: 1px solid {BORDER}; border-radius: 12px;
    padding: .25rem; width: fit-content;
}}
[data-testid="stTabs"] [role="tablist"]::after, [data-testid="stTabs"] > div:first-child::after {{ display: none; }}
[data-testid="stTabs"] > div:first-child {{ border: none; box-shadow: none; }}
[data-testid="stTab"] {{
    padding: .45rem 1.2rem; border-radius: 9px; color: {MUTED}; font-weight: 600; height: auto;
    transition: background .15s ease, color .15s ease, box-shadow .15s ease;
}}
[data-testid="stTab"] p {{ font-weight: 600; }}
[data-testid="stTab"]:hover {{ color: {TEXT}; }}
[data-testid="stTab"][aria-selected="true"] {{
    background: #FFFFFF; color: {ACCENT};
    box-shadow: 0 1px 3px rgba(15,23,42,.10), 0 0 0 1px rgba(8,145,178,.18);
}}
[data-testid="stTabs"] .react-aria-SelectionIndicator {{ display: none; }}

/* チャットの吹き出し (表示時に短いフェードイン) */
@keyframes rise {{ from {{ opacity: 0; transform: translateY(6px); }} to {{ opacity: 1; transform: none; }} }}
[data-testid="stChatMessage"] {{
    position: relative; background: #FFFFFF; border: 1px solid {BORDER}; border-radius: 16px;
    padding: 1rem 1.25rem; margin-bottom: .8rem;
    box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 6px 18px -10px rgba(15,23,42,.12);
    animation: rise .35s ease both;
}}
[data-testid="stChatMessage"]::before {{
    content: ""; position: absolute; left: 0; top: 14px; bottom: 14px; width: 3px; border-radius: 0 3px 3px 0;
    background: {GRADIENT};
}}
/* user の吹き出しは淡いグラデーションの地 (アイコンを指定すると testid では区別できないので aria-label で見分ける) */
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {{
    background: linear-gradient(135deg, rgba(8,145,178,.07), rgba(124,58,237,.06));
    border-color: rgba(8,145,178,.25);
}}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"])::before {{ display: none; }}
[data-testid="stChatMessageAvatarCustom"], [data-testid="stChatMessageAvatarAssistant"] {{
    background: {GRADIENT}; border-radius: 10px; box-shadow: 0 4px 10px -4px rgba(8,145,178,.6);
}}
[data-testid="stChatMessageAvatarCustom"] *, [data-testid="stChatMessageAvatarAssistant"] * {{ color: #FFFFFF !important; }}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stChatMessageAvatarCustom"] {{
    background: #FFFFFF; border: 1px solid rgba(8,145,178,.35); box-shadow: none;
}}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stChatMessageAvatarCustom"] * {{
    color: {ACCENT} !important;
}}
[data-testid="stChatInput"] {{
    border-radius: 16px; border: 1px solid {BORDER}; background: #FFFFFF;
    box-shadow: 0 8px 24px -12px rgba(15,23,42,.18);
    transition: border-color .15s ease, box-shadow .15s ease;
}}
[data-testid="stChatInput"]:focus-within {{
    border-color: {ACCENT}; box-shadow: 0 0 0 3px {ACCENT_RING}, 0 10px 28px -12px rgba(124,58,237,.35);
}}
[data-testid="stChatInputSubmitButton"]:not(:disabled) {{ background: {GRADIENT}; color: #FFFFFF; border-radius: 10px; }}

/* メトリック (大きな数字)。上辺にグラデーションの線 */
[data-testid="stMetric"] {{
    position: relative; overflow: hidden;
    background: #FFFFFF; border: 1px solid {BORDER}; border-radius: 14px; padding: 1rem 1.15rem .9rem;
    box-shadow: 0 1px 2px rgba(15,23,42,.04);
}}
[data-testid="stMetric"]::before {{ content: ""; position: absolute; inset: 0 0 auto 0; height: 3px; background: {GRADIENT}; }}
[data-testid="stMetricLabel"] {{ color: {MUTED}; }}
[data-testid="stMetricLabel"] p {{ font-size: .78rem; font-weight: 600; letter-spacing: .04em; }}
[data-testid="stMetricValue"] {{ color: {TEXT}; font-weight: 600; letter-spacing: -.02em; }}

/* 表・折りたたみ・通知・ダイアログ・処理中の枠 */
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 12px; overflow: hidden; }}
[data-testid="stExpander"] details {{ border: 1px solid {BORDER}; border-radius: 12px; background: rgba(248,250,252,.8); }}
[data-testid="stExpander"] summary {{ font-weight: 600; }}
[data-testid="stExpander"] summary:hover {{ color: {ACCENT}; }}
[data-testid="stAlert"] {{ border-radius: 12px; }}
[data-testid="stAlertContainer"] {{ border-radius: 12px; border-left: 3px solid currentColor; }}
[data-testid="stCaptionContainer"] {{ color: {MUTED}; }}
div[role="dialog"] {{ border-radius: 18px; box-shadow: 0 30px 80px -20px rgba(15,23,42,.35); }}
[data-testid="stProgress"] [role="progressbar"] > div > div {{ background: {GRADIENT}; }}
hr {{ border-color: {BORDER}; }}

/* 根拠カード (熟練者ナレッジ・設計タブの質問の回答の下に並べるカードの原文) */
.ev-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: .8rem; margin: .4rem 0 .2rem; }}
.ev-card {{
    position: relative; overflow: hidden; background: #FFFFFF; border: 1px solid {BORDER}; border-radius: 14px;
    padding: .95rem 1.05rem .85rem; box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 22px -14px rgba(15,23,42,.25);
    animation: rise .35s ease both; transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease;
}}
.ev-card::before {{ content: ""; position: absolute; inset: 0 0 auto 0; height: 3px; background: {GRADIENT}; }}
.ev-card.related::before {{ background: #CBD5E1; }}
.ev-card:hover {{ transform: translateY(-2px); border-color: rgba(8,145,178,.35); box-shadow: 0 14px 30px -14px rgba(8,145,178,.35); }}
.ev-head {{ display: flex; align-items: center; gap: .45rem; flex-wrap: wrap; margin-bottom: .35rem; }}
.ev-id {{
    font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: .72rem; font-weight: 600; letter-spacing: .04em;
    color: #FFFFFF; background: {GRADIENT}; padding: .12rem .5rem; border-radius: 6px;
}}
.ev-card.related .ev-id {{ background: {MUTED}; }}
.ev-badge {{ font-size: .7rem; font-weight: 600; padding: .1rem .5rem; border-radius: 999px; border: 1px solid {BORDER}; color: {MUTED}; background: {PANEL}; }}
.ev-badge.label {{ color: {ACCENT}; border-color: rgba(8,145,178,.35); background: {ACCENT_SOFT}; }}
.ev-badge.ok {{ color: {OK}; border-color: rgba(5,150,105,.35); background: rgba(5,150,105,.08); }}
.ev-badge.warn {{ color: #B45309; border-color: rgba(217,119,6,.40); background: rgba(217,119,6,.08); }}
.ev-title {{ font-weight: 700; font-size: .98rem; line-height: 1.45; color: {TEXT}; margin: .1rem 0 .15rem; }}
.ev-sub {{ font-size: .78rem; color: {MUTED}; margin-bottom: .55rem; }}
.ev-rows {{ display: grid; grid-template-columns: fit-content(9.5em) 1fr; gap: .35rem .6rem; font-size: .86rem; line-height: 1.6; }}
.ev-rows dt {{ color: {ACCENT}; font-weight: 600; font-size: .76rem; padding-top: .12rem; }}
.ev-rows dd {{ margin: 0 !important; color: {TEXT}; white-space: pre-wrap; font-size: .86rem !important; line-height: 1.6; }}
.ev-rows dt.none {{ display: none; }}
.ev-rows dt.none + dd {{ grid-column: 1 / -1; }}
.ev-foot {{ margin-top: .7rem; padding-top: .55rem; border-top: 1px dashed {BORDER}; font-size: .72rem; color: {MUTED}; line-height: 1.6; }}
.ev-tags {{ display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .45rem; }}
.ev-tags span {{ font-size: .68rem; color: #155E75; background: rgba(8,145,178,.07); border-radius: 6px; padding: .05rem .4rem; }}

/* 動きを減らす設定の利用者には、アニメーションを止める */
@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{ animation: none !important; transition: none !important; }}
}}
</style>
"""


def _template() -> go.layout.Template:
    """Plotly のグラフ共通の見た目 (背景透過・薄い格子線・配色)。"""
    axis = dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER, tickfont=dict(color=MUTED),
                title=dict(font=dict(color=MUTED)), showline=True, ticks="outside", tickcolor=BORDER)
    return go.layout.Template(layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, 'Noto Sans JP', sans-serif", color=TEXT),
        colorway=[ACCENT, ACCENT2, OK, NG, "#D97706"],
        xaxis=axis, yaxis=axis,
        margin=dict(l=56, r=24, t=56, b=48),
        legend=dict(font=dict(color=MUTED), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=BORDER, font=dict(color=TEXT)),
    ))


def apply() -> None:
    """CSS を注入し、Plotly の既定テンプレートをライトにする。set_page_config の後で呼ぶ。"""
    pio.templates["bpf_light"] = _template()
    pio.templates.default = "bpf_light"
    st.markdown(_CSS, unsafe_allow_html=True)


def header(tag: str, title: str, subtitle: str) -> None:
    """画面上部のタイトル (小さなタグ + グラデーションの見出し + 細い線 + 説明)。"""
    st.markdown(f'<div class="hero"><span class="tag">{tag}</span><h1>{title}</h1>'
                f'<div class="bar"></div><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def avatar(role: str) -> str:
    """チャットの吹き出しのアイコン (role は "user" か "assistant")。"""
    return AVATAR_USER if role == "user" else AVATAR_ASSISTANT


def _certainty_class(certainty: str) -> str:
    """確度のバッジの色: 実測で確認済みは緑、推定・伝聞は橙、それ以外 (架空など) は灰色。"""
    if "実測" in certainty:
        return "ok"
    if "推定" in certainty or "伝聞" in certainty:
        return "warn"
    return ""


def evidence_cards(cards: list[dict]) -> None:
    """根拠カード (経験カード・部品傾向カード) を並べて描く。cards の各要素は app.evidence_card() が作る辞書 (文言は原文のまま、ここで HTML エスケープする)。"""
    esc = html.escape
    parts = []
    for card in cards:
        related = card["label"] != "根拠"
        badges = [f'<span class="ev-badge label">{esc(card["label"])}</span>']
        if card["category"]:
            badges.append(f'<span class="ev-badge">{esc(card["category"])}</span>')
        if card["certainty"]:
            badges.append(f'<span class="ev-badge {_certainty_class(card["certainty"])}" title="{esc(card["certainty"])}">'
                          f'確度: {esc(card["certainty"].split("(")[0].split("（")[0].strip())}</span>')
        rows = "".join(f'<dt class="{"" if k else "none"}">{esc(k)}</dt><dd>{esc(v)}</dd>' for k, v in card["rows"])
        foot = "<br>".join(f"{esc(k)}: {esc(v)}" for k, v in card["foot"])
        tags = "".join(f"<span>#{esc(t)}</span>" for t in card["tags"])
        parts.append(
            f'<div class="ev-card{" related" if related else ""}">'
            f'<div class="ev-head"><span class="ev-id">{esc(card["id"])}</span>{"".join(badges)}</div>'
            + (f'<div class="ev-title">{esc(card["title"])}</div>' if card["title"] else "")
            + (f'<div class="ev-sub">{esc(card["subtitle"])}</div>' if card["subtitle"] else "")
            + (f'<dl class="ev-rows">{rows}</dl>' if rows else "")
            + (f'<div class="ev-foot">{foot}' + (f'<div class="ev-tags">{tags}</div>' if tags else "") + "</div>"
               if foot or tags else "")
            + "</div>")
    st.markdown(f'<div class="ev-grid">{"".join(parts)}</div>', unsafe_allow_html=True)
