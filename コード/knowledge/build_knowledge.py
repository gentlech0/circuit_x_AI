"""Difyナレッジ用の部品傾向カード (PART-*) を データ/ の単体スイープから生成する。

目的は、設計タブの質問 (例: 「L2を下げると周波数は?」) に、根拠のカードを付けて答えられるようにすること
(dify/design_chatflow.yml の action: chat が検索する)。カードを根拠に部品定数や探索範囲を LLM に決めさせることはしない
(探索計画は 2026-12-04 に削除。範囲は search_range.py、定数は Optuna が決める。1_プロジェクト概要.md §4)。
生の数値行は登録しない。

    python コード/knowledge/build_knowledge.py

出力は データ/特徴量の傾向/02_part_trends.md と 図/特徴量の傾向/PART-*.svg。1ファイルに複数のカードを入れ、
カードの区切りは単独行の "---"。Difyへ登録するときはチャンク区切り文字を "\\n---\\n" に設定する。
表や関係の説明はSVG図 (コード/knowledge/svg_figures.py) にし、カードからは ![説明](../../図/特徴量の傾向/ID.svg) で参照する。
LLMが検索で読むのは本文と画像の説明文なので、質問に答える根拠になる数値・判定は説明文にも残す。

初めて読む人向けのメモ:
  - カード: Dify のナレッジに登録する短い文書。「## [ID] 見出し」「キーワード: …」「図 (説明文付き)」の形。
    部品ごとに1枚 (PART-C1 〜 PART-L3 の16枚)。
  - 画像の説明文 (![ここ](…)) が大事: Dify は画像を見られないので、図の中身を説明文に文章で書いておく。
  - 単体スイープ: 1部品だけを 0.25〜50 で動かし、各値で VTUNE を 0.5〜4.5V で振ったシミュレーション結果。
    1行 = (動かした部品 Ref, その値 Val, VTUNE) と、そのときの fpeak・gain・img。
    1部品ずつ動かした結果なので、複数の部品を同時に変えたときの効き方は分からない (カードの値の区間を組み合わせない)。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# optimizer/ フォルダのファイル (config.py など) を import できるように、探す場所に追加する
# (noqa: E402 は「import がファイルの先頭に無い」という書式チェックの警告を出さない印)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "optimizer"))
import config as cfg  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import svg_figures as figs  # noqa: E402

OUT_DIR = cfg.DATA_DIR / "特徴量の傾向"  # カード (md) の出力先
FIG_DIR = cfg.ROOT_DIR / "図" / "特徴量の傾向"  # 図 (svg) の出力先 (svg は 図/ にまとめる)
SEP = "\n\n---\n\n"  # カードとカードの区切り (Dify はここで分けて、1カード = 1チャンクにする)
BAND_MARGIN_MHZ = 5.0  # 帯域内の特性を見るとき、帯域の外側に含める幅
JUMP_RATIO = 2.5       # VTUNE1段でのfpeak変化が中央値のこの倍を超えたら不連続とみなす
NEAR_GAIN_DB, NEAR_IMG_DB = 0.0, 30.0  # 仕様未達でも「あと少し」とみなす下限


def figure(card_id: str, svg: str, alt: str) -> str:
    """SVGを 図/特徴量の傾向/ に保存し、カードに貼る画像リンクを返す。"""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    (FIG_DIR / f"{card_id}.svg").write_text(svg, encoding="utf-8")
    return f"![{alt}](../../図/特徴量の傾向/{card_id}.svg)"  # md (データ/特徴量の傾向/) からの相対パス


# ---------------------------------------------------------------- 集計

def load_single() -> pd.DataFrame:
    """単体スイープの CSV を読み、MHz 単位の周波数の列 f を足す。"""
    df = pd.read_csv(cfg.SINGLE_CSV).rename(columns={"Unnamed: 0": "Ref"})
    df["f"] = df["fpeak"] / 1e6  # Hz → MHz
    return df


def summarize_cases(single: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    """(Ref, Val) を1事例とし、VTUNE走査での可変範囲と、帯域 lo〜hi 内の特性をまとめる。"""
    rows = []
    # groupby: 「どの部品を・いくつにしたか」が同じ行 (= VTUNE だけが違う行) をまとめて1事例として扱う
    for (ref, val), g in single.groupby(["Ref", "Val"]):
        g = g.sort_values("VTUNE12")  # VTUNE の小さい順に並べる
        f = g["f"].to_numpy()
        steps = np.diff(f)  # VTUNE を1段上げたときの周波数の増え方
        inband = g[g["f"].between(lo - BAND_MARGIN_MHZ, hi + BAND_MARGIN_MHZ)]  # 目標帯域の中 (少し余裕を持たせる) の行
        rows.append({
            "Ref": ref, "Val": float(val),
            "fmin": f.min(), "fmax": f.max(),  # VTUNE で動かせる周波数の最小・最大
            # 安定 = VTUNE を上げると周波数が必ず上がり、急な飛び (不連続) も無い
            "stable": bool(np.all(steps > 0) and steps.max() <= JUMP_RATIO * np.median(steps)),
            "gain_all": g["gain"].min(), "img_all": g["img"].min(),  # VTUNE 全体での最小
            "gain_in": inband["gain"].min() if len(inband) else np.nan,
            "img_in": inband["img"].min() if len(inband) else np.nan,
        })
    cases = pd.DataFrame(rows)
    # 判定の列を足す (& は「かつ」、~ は「否定」。pandas では and / not の代わりにこれを使う)
    cases["mid"] = (cases["fmin"] + cases["fmax"]) / 2  # 可変範囲の真ん中
    cases["covers"] = (cases["fmin"] <= lo) & (cases["fmax"] >= hi)  # 目標帯域を覆える
    # 満たす = 覆える かつ 安定 かつ 帯域内の gain・img が下限以上
    cases["meets"] = (
        cases["covers"] & cases["stable"]
        & (cases["gain_in"] >= cfg.GAIN_MIN_DB) & (cases["img_in"] >= cfg.IMG_MIN_DB)
    )
    # あと少し = 覆えて安定だが仕様未達、ただし gain・img が「あと少し」の下限以上
    near = (
        cases["covers"] & cases["stable"] & ~cases["meets"]
        & (cases["gain_in"] >= NEAR_GAIN_DB) & (cases["img_in"] >= NEAR_IMG_DB)
    )
    # np.select: 上の条件から順に見て、最初に当てはまったものの名前を付ける (どれでもなければ none)
    cases["status"] = np.select(
        [~cases["stable"], cases["meets"], near, cases["covers"]],
        ["unstable", "meets", "near", "poor"], default="none",
    )
    return cases


def val_ranges(values: list[float], step: float = 1.0) -> str:
    """連続した値をまとめて "a〜b, c" の形にする (スイープ刻みは約1.0)。"""
    if not values:
        return "なし"
    values = sorted(values)
    groups, start, prev = [], values[0], values[0]  # まとめた区間の一覧・今の区間の始まり・直前の値
    for v in values[1:]:
        if v - prev > step * 1.5:  # 前の値から離れている = 区間が途切れた
            groups.append((start, prev))
            start = v
        prev = v
    groups.append((start, prev))
    return ", ".join(f"{a:.2f}" if a == b else f"{a:.2f}〜{b:.2f}" for a, b in groups)


def slope_near(cases: pd.DataFrame, ref: str, column: str) -> float:
    """公称値の前後2点ずつで直線近似した傾き (1単位あたり)。"""
    part = cases[cases["Ref"] == ref].sort_values("Val").reset_index(drop=True)
    i = int((part["Val"] - cfg.BASE_PARAMS[ref]).abs().idxmin())  # 公称値に一番近い行の番号
    near = part.iloc[max(i - 2, 0): i + 3]  # その前後2点ずつ (計5点)
    # polyfit(x, y, 1): 1次式 y = a*x + b を当てはめる。[0] が傾き a
    return float(np.polyfit(near["Val"], near[column], 1)[0])


# ---------------------------------------------------------------- カード

def part_cards(single: pd.DataFrame) -> list[str]:
    """部品傾向のカード (PART-*、16枚): 部品ごとに、値を変えると周波数・gain・img がどう動くか。"""
    lo, _, hi = cfg.targets_from_band(cfg.DEFAULT_CENTER_MHZ, cfg.DEFAULT_BANDWIDTH_MHZ)
    cases = summarize_cases(single, lo, hi)
    # 公称回路の可変範囲の中点 (C1 を動かした事例の中央値で代用。C1 は周波数にほとんど効かないため)
    nominal_mid = float(cases[cases["Ref"] == "C1"]["mid"].median())

    # 部品ごとの「+1 したときの中点の動き」(感度)。絶対値の大きい順 = 周波数によく効く順に並べる
    impact = {
        ref: slope_near(cases, ref, "mid") for ref in cfg.REFS
    }
    ranked = sorted(cfg.REFS, key=lambda r: abs(impact[r]), reverse=True)

    cards = []
    for ref in ranked:
        unit = cfg.unit_of(ref)
        part = cases[cases["Ref"] == ref].sort_values("Val")
        s_mid = impact[ref]
        s_gain = slope_near(cases, ref, "gain_all")
        s_img = slope_near(cases, ref, "img_all")
        # 感度の大きさで、部品の役割の説明を3段階に分ける
        way = "下げる" if s_mid < 0 else "上げる"
        if abs(s_mid) >= 4.0:
            role = f"fpeakへの感度が大きく、帯域を動かす主役になる。帯域を上へ動かすには値を{way}"
        elif abs(s_mid) >= 1.0:
            role = f"fpeakへの感度は中程度で、帯域の微調整に向く。帯域を上へ動かすには値を{way}"
        else:
            role = "fpeakへの感度が小さく、帯域を動かす部品には向かない。gain / imgへの効き方を見て補助的に使う"

        # 帯域を覆えた値を「満たす / あと少し / 劣る」に分けて、値の区間の文章にする
        cover = part[part["covers"] & part["stable"]]
        near = cover[~cover["meets"] & (cover["gain_in"] >= NEAR_GAIN_DB) & (cover["img_in"] >= NEAR_IMG_DB)]
        poor = cover[~cover["meets"] & ~cover.index.isin(near.index)]
        if len(cover):
            coverage = (f"仕様を満たす値: {val_ranges(part[part['meets']]['Val'].tolist())}。"
                        f"あと少し (gain≥{NEAR_GAIN_DB:g}dB・img≥{NEAR_IMG_DB:g}dB): {val_ranges(near['Val'].tolist())}。"
                        f"gain/imgが劣り避ける: {val_ranges(poor['Val'].tolist())}")
        else:
            coverage = "安定してカバーできる値なし"
        unstable = val_ranges(part[~part['stable']]['Val'].tolist())
        chart = figure(f"PART-{ref}", figs.fig_part(
            ref, unit, cfg.BASE_PARAMS[ref],
            [{"val": r.Val, "fmin": r.fmin, "fmax": r.fmax, "status": r.status} for r in part.itertuples()],
            lo, hi, (s_mid, s_gain, s_img), role + "。"),
            f"図: {ref}の値(0.25〜50{unit})ごとのVTUNE可変範囲と目標帯域{lo:g}〜{hi:g}MHzのカバー状況。公称{cfg.BASE_PARAMS[ref]:g}{unit}、+1{unit}あたりの中点{s_mid:+.1f}MHz・最小gain{s_gain:+.2f}dB・最小img{s_img:+.2f}dB。{role}。公称回路の可変範囲の中点は約{nominal_mid:.0f}MHz。{coverage}。VTUNE応答が不安定で避ける値: {unstable}")

        cards.append(f"""## [PART-{ref}] 部品傾向: {ref} ({'コンデンサ' if ref.startswith('C') else 'コイル'}、公称{cfg.BASE_PARAMS[ref]:g}{unit})

キーワード: {ref}, 感度, 傾向, 帯域を動かす

{chart}""")
    return cards


def write(name: str, title: str, cards: list[str]) -> None:
    """カードを区切り (SEP) でつないで1つの md ファイルに書き出す。"""
    path = OUT_DIR / name
    path.write_text(f"# {title}\n\n" + SEP.join(cards) + "\n", encoding="utf-8")
    print(f"{path.relative_to(cfg.ROOT_DIR)}: {len(cards)}枚")


def main() -> None:
    """部品傾向カードを作る (データだけで作れるので、モデルは使わない)。"""
    OUT_DIR.mkdir(exist_ok=True)
    write("02_part_trends.md", "部品傾向カード", part_cards(load_single()))


if __name__ == "__main__":
    main()
