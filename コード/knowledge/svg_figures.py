"""build_knowledge.py (部品傾向カードの図) と build_doc_figures.py が使うSVG図の描画部品 (標準ライブラリのみ)。

各 fig_* 関数は SVG文字列を返す。背景は白で塗り、ライト/ダーク表示のどちらでも読めるようにしている。
色は「満たす=緑 / あと少し=黄 / 劣る=橙赤 / 不安定=灰の斜線 / 未カバー=薄灰」で全図共通。

初めて読む人向けのメモ:
  - SVG: 図を「四角をここに描く」「文字をここに書く」というタグの文字列で表す画像の形式。
    座標の原点は左上 (0, 0) で、x は右へ、y は下へ行くほど大きくなる。
  - Canvas: 図1枚分の入れ物。rect() や text() を呼ぶたびにタグを1つずつためていき、
    最後に render() で <svg> … </svg> の1つの文字列にまとめる。
  - fig_* 関数: build_knowledge.py が集計した数値を受け取り、カードに載せる図を1枚描いて返す。
    グラフは「値 → 画面の座標」に直す小さな関数 (X = lambda v: …、Y = lambda f: …) を作ってから描く。
"""

from __future__ import annotations

import math
from html import escape

# 文字のフォント (左から順に、見る人のパソコンにあるものが使われる)
FONT = "'Noto Sans CJK JP','Noto Sans JP','Hiragino Sans','Yu Gothic',Meiryo,sans-serif"
# 色 (#RRGGBB の16進数)。INK=本文の文字、MUTED=薄い文字・線、GRID=罫線、PAPER=背景の白
INK, MUTED, GRID, PAPER = "#1f2937", "#6b7280", "#dfe4ea", "#ffffff"
ACCENT, ACCENT_BG = "#2f6fdb", "#e8f0fd"  # 強調の青 (線・文字) と、その薄い塗り
AMBER, AMBER_BG = "#b7791f", "#fdf3dc"    # 注意の黄土色と、その薄い塗り
# 判定ごとの色: 満たす (緑)・あと少し (黄)・劣る (橙赤)・不安定 (灰)・カバーできない (薄灰)
C_MEETS, C_NEAR, C_POOR, C_UNST, C_NONE = "#2a9d6f", "#e9b23b", "#d9623b", "#9ca3af", "#cfd6df"
# 判定の名前 → 塗り。"url(#hatch)" は render() で定義する斜線の模様
STATUS_COLOR = {"meets": C_MEETS, "near": C_NEAR, "poor": C_POOR, "unstable": "url(#hatch)", "none": C_NONE}
# 判定の名前 → 凡例に出す説明
STATUS_LABEL = {
    "meets": "仕様を満たす",
    "near": "あと少し (他部品と組む候補)",
    "poor": "カバーするがgain/imgが劣る",
    "unstable": "VTUNE応答が不安定",
    "none": "帯域をカバーできない",
}
POS, NEG = "#2f6fdb", "#e07b39"  # 変化量の符号 (+ / −)


def tw(s: str, size: float) -> float:
    """文字列の描画幅の概算 (全角=size、半角=0.56*size)。"""
    # 文字コードが 0x2E80 より大きい = 漢字・かななどの全角文字とみなす
    return sum(size if ord(c) > 0x2E80 else size * 0.56 for c in s)


def wrap(s: str, width_px: float, size: float) -> list[str]:
    """文字列を、幅 width_px に収まるように行に分ける (1文字ずつ幅を足し、超えたら次の行へ)。"""
    out, cur, w = [], "", 0.0  # 出来上がった行の一覧・作りかけの行・その幅
    for ch in s:
        cw = size if ord(ch) > 0x2E80 else size * 0.56
        if w + cw > width_px and cur:
            out.append(cur)
            cur, w = "", 0.0
        cur += ch
        w += cw
    if cur:
        out.append(cur)
    return out


class Canvas:
    """SVG の図1枚。描く命令を呼ぶたびにタグを self.parts にため、render() で1つの文字列にする。

    引数の名前の決まり: fill=塗りの色、stroke=枠線の色、sw=枠線の太さ、rx=角の丸み、dash=破線の模様 ("5 3" なら 5 描いて 3 空ける)
    """

    def __init__(self, w: float, h: float, title: str, desc: str = ""):
        # w, h: 図の幅と高さ。title, desc: 図の題名と説明 (画面には出ないが、読み上げソフトや検索で使われる)
        self.w, self.h, self.title, self.desc = w, h, title, desc
        self.parts: list[str] = []  # ためていく SVG のタグ

    def add(self, s: str) -> None:
        """SVG のタグを1つそのまま足す。"""
        self.parts.append(s)

    def rect(self, x, y, w, h, fill="none", stroke=None, rx=0, sw=1, opacity=None, dash=None):
        """四角形。(x, y) は左上の角。"""
        # 指定があった属性だけを足していく (f'…' は {} の中に変数の値を埋め込む書き方。:.1f は小数1桁)
        a = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        a += f' opacity="{opacity}"' if opacity is not None else ""
        a += f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" rx="{rx}" fill="{fill}"{a}/>')

    def line(self, x1, y1, x2, y2, stroke=GRID, sw=1, dash=None, arrow=False):
        """(x1, y1) から (x2, y2) への直線 (arrow=True なら終点に矢じり)。"""
        a = f' stroke-dasharray="{dash}"' if dash else ""
        a += ' marker-end="url(#arr)"' if arrow else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{a}/>')

    def circle(self, x, y, r, fill=INK, stroke=None, sw=1):
        """中心 (x, y)・半径 r の円。"""
        a = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"{a}/>')

    def text(self, x, y, s, size=13, fill=INK, anchor="start", weight="normal", rotate=None):
        """1行の文字。anchor は x がどこに来るか (start=左端、middle=中央、end=右端)。y は文字の下端 (ベースライン)。"""
        t = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate else ""
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{t}>{escape(s)}</text>'  # escape: < や & をそのまま表示できる形に直す
        )

    def paragraph(self, x, y, s, width, size=12, fill=MUTED, lh=None, anchor="start", weight="normal") -> float:
        """折り返して描画し、最後の行の次のy座標を返す。"""
        lh = lh or size * 1.45
        for line in wrap(s, width, size):
            self.text(x, y, line, size, fill, anchor, weight)
            y += lh
        return y

    def box(self, x, y, w, h, title, sub="", fill=ACCENT_BG, stroke=ACCENT, title_size=15, sub_size=12):
        """見出し (太字) と説明 (sub。文字列か、文字列のリスト) の入った角丸の箱。"""
        self.rect(x, y, w, h, fill, stroke, rx=8, sw=1.5)
        self.text(x + w / 2, y + 26, title, title_size, INK, "middle", "bold")
        yy = y + 48
        for part in ([sub] if isinstance(sub, str) else sub):
            if part:
                yy = self.paragraph(x + w / 2, yy, part, w - 4, sub_size, MUTED, anchor="middle")

    def chip(self, x, y, s, fill=PAPER, stroke=GRID, color=INK, size=12, h=24, weight="normal") -> float:
        """文字に合わせた幅の、両端が丸い小さな札。幅を返すので、続けて右に並べるときに使う。"""
        w = tw(s, size) + 18
        self.rect(x, y, w, h, fill, stroke, rx=h / 2)
        self.text(x + w / 2, y + h / 2 + size * 0.36, s, size, color, "middle", weight)
        return w

    def legend(self, x, y, keys: list[str], size=11.5) -> None:
        """判定の色の凡例 (色の四角 + 説明) を横に並べる。"""
        for k in keys:
            self.rect(x, y - 10, 14, 14, STATUS_COLOR[k], C_UNST if k == "unstable" else None, rx=2)
            self.text(x + 20, y + 2, STATUS_LABEL[k], size, INK)
            x += 20 + tw(STATUS_LABEL[k], size) + 18

    def render(self) -> str:
        """ためたタグを <svg> で包み、SVG ファイルの中身になる文字列を返す。

        <defs> には、後から名前で使う部品を定義しておく: 矢じり (#arr) と斜線の模様 (#hatch)。
        最初に全体を白で塗るので、ダーク表示の画面でも読める。
        """
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w:g} {self.h:g}" width="{self.w:g}" '
            f'height="{self.h:g}" font-family="{FONT}" role="img">'
            f"<title>{escape(self.title)}</title>"
            + (f"<desc>{escape(self.desc)}</desc>" if self.desc else "")
            + '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker>'
            f'<pattern id="hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            f'<rect width="5" height="5" fill="#eceff3"/><line x1="0" y1="0" x2="0" y2="5" stroke="{C_UNST}" stroke-width="2"/></pattern></defs>'
            f'<rect width="{self.w:g}" height="{self.h:g}" fill="{PAPER}"/>'
        )
        return head + "".join(self.parts) + "</svg>\n"


def _heading(c: Canvas, s: str, sub: str = "") -> None:
    """図の左上に見出し (と小見出し) を書く。"""
    c.text(24, 30, s, 16, INK, weight="bold")
    if sub:
        c.text(24, 50, sub, 12, MUTED)


# ---------------------------------------------------------------- 設計方針

def fig_part(ref: str, unit: str, nominal: float, rows: list[dict], lo: float, hi: float,
             slopes: tuple[float, float, float], role: str) -> str:
    """rows: 値ごとに {val, fmin, fmax, status}。

    PART-* の図: 1部品の値を横軸、VTUNE で動かせる周波数の範囲を縦の棒にし、目標帯域 (青い帯) と重ねる。
    棒の色は判定 (満たす・あと少し・…)。下の欄に、公称値付近で +1 したときの変化量 (slopes) を出す。
    """
    W, H = 900, 456  # 図の幅・高さ
    ml, mr, mt, mb = 66, 24, 90, 96  # グラフの周りの余白 (左・右・上・下)
    c = Canvas(W, H, f"{ref} の値を変えたときのVTUNE可変範囲",
               f"{ref}を0.25〜50{unit}で振ったときの周波数の可変範囲と、目標帯域{lo:g}〜{hi:g}MHzのカバー状況")
    _heading(c, f"{ref}: 値ごとのVTUNE可変範囲 (棒) と目標帯域 {lo:g}〜{hi:g}MHz")
    c.legend(24, 58, ["meets", "near", "poor", "unstable", "none"], 11)
    vmax = max(r["val"] for r in rows)
    ymin = 50 * math.floor((min(min(r["fmin"] for r in rows), lo - 20)) / 50)
    ymax = 50 * math.ceil((max(max(r["fmax"] for r in rows), hi + 20)) / 50)
    pw, ph = W - ml - mr, H - mt - mb  # グラフの描ける部分の幅・高さ
    X = lambda v: ml + v / vmax * pw  # 部品の値 → x 座標
    Y = lambda f: mt + ph - (f - ymin) / (ymax - ymin) * ph  # 周波数 → y 座標 (上ほど高い周波数なので引き算)
    # 50MHz ごとの横の罫線と目盛り
    for f in range(int(ymin), int(ymax) + 1, 50):
        c.line(ml, Y(f), W - mr, Y(f), GRID)
        c.text(ml - 8, Y(f) + 4, str(f), 10.5, MUTED, "end")
    c.text(ml - 8, mt - 8, "MHz", 10.5, MUTED, "end")
    c.rect(ml, Y(hi), pw, Y(lo) - Y(hi), ACCENT, opacity=0.13)  # 目標帯域の青い帯
    c.line(ml, Y(hi), W - mr, Y(hi), ACCENT, 1.2, "5 3")
    c.line(ml, Y(lo), W - mr, Y(lo), ACCENT, 1.2, "5 3")
    bw = max(pw / len(rows) * 0.78, 2.0)  # 棒の幅 (間に少しすき間を空ける)
    # 値ごとの棒: 下端 = VTUNE で動かせる最低の周波数、上端 = 最高の周波数
    for r in rows:
        col = STATUS_COLOR[r["status"]]
        c.rect(X(r["val"]) - bw / 2, Y(r["fmax"]), bw, Y(r["fmin"]) - Y(r["fmax"]), col)
    for txt, yy in [(f"目標帯域 上限 {hi:g}", Y(hi) - 4), (f"下限 {lo:g}", Y(lo) + 14)]:
        c.rect(W - mr - tw(txt, 10.5) - 8, yy - 11, tw(txt, 10.5) + 8, 15, PAPER, rx=3, opacity=0.9)
        c.text(W - mr - 4, yy, txt, 10.5, ACCENT, "end", "bold")
    c.line(X(nominal), mt, X(nominal), mt + ph, INK, 1.4, "4 3")
    c.text(X(nominal) + 5, mt + 12, f"公称 {nominal:g}{unit}", 11, INK, weight="bold")
    c.line(ml, mt + ph, W - mr, mt + ph, MUTED)
    for v in range(0, int(vmax) + 1, 10):
        c.line(X(v), mt + ph, X(v), mt + ph + 5, MUTED)
        c.text(X(v), mt + ph + 19, str(v), 10.5, MUTED, "middle")
    c.text(W - mr, mt + ph + 34, f"{ref} の値 [{unit}]", 11, MUTED, "end")

    # 下の欄: 公称値付近で 1 増やしたときの変化量 (青 = 増える、橙 = 減る)
    s_mid, s_gain, s_img = slopes
    y = H - 42
    c.rect(24, y - 16, W - 48, 52, "#fafbfc", GRID, rx=6)
    c.text(36, y + 2, f"公称値付近で {ref} を +1{unit}:", 12, INK, weight="bold")
    x = 36 + tw(f"公称値付近で {ref} を +1{unit}:", 12) + 12
    for label, v, fmt in [("中点", s_mid, "{:+.1f}MHz"), ("最小gain", s_gain, "{:+.2f}dB"), ("最小img", s_img, "{:+.2f}dB")]:
        s = f"{label} {fmt.format(v)}"
        col = POS if v > 0 else NEG
        x += c.chip(x, y - 11, s, PAPER, col, INK, 12, 22, "bold") + 8
    c.text(36, y + 24, role, 11.5, MUTED)
    return c.render()
