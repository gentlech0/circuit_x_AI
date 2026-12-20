"""選んだ部品の探索範囲を、サロゲートで1部品ずつ走査して自動で決める。

実際の設計では、最適解がどこにあるかを知らないまま、広いスイープ範囲 (0.25〜50) から探し始める。
広い範囲のまま Optuna を回すと、200試行では制約を満たす解が見つからない (1000試行・約30秒でも目標によっては0件)。
ここでは事前の当たりなしに、目標と仕様に合わせて部品ごとの範囲をその都度絞る (約20秒)。
config.SEARCH_RANGE は 2025年に最適解の位置を知った上で設定した固定の範囲で、比較の参考値にとどまる。

手順:
  1. 起点は公称回路 (選んだ部品も公称値)
  2. fpeak への寄与率が大きい部品から順に、1部品だけを走査グリッド (0.25〜50 の対数等間隔) 上で動かし、
     違反量 (下記) が最小の値へ移す。これを全部品について AUTO_RANGE_PASSES 周くり返す
     (帯域を動かす部品で先に周波数を合わせ、残りの部品で gain / img を整える順になる)
  3. 最後の起点で各部品をもう一度走査し、違反量が「最小値 + AUTO_RANGE_DELTA」以下で連続する区間を範囲にする
     (両端に1グリッド分の余裕を足す)

違反量は Optuna の制約と同じ3項 (周波数誤差・gain不足・img不足) を AUTO_RANGE_SCALE で割って足したもの。
「数値の探索は数値の道具で行う」方針 (1_プロジェクト概要.md §4) の一部で、範囲そのものはLLMに出させない
(LLM がナレッジから範囲を決める探索計画は、部品どうしの影響を無視した範囲を出したため 2026-12-04 に削除)。

1部品ずつしか動かさないので、学習データ (単一部品スイープ + 公称値近傍のマルチスイープ) から
大きく外れた組み合わせには入りにくい。全部品をフルレンジで同時に粗探索すると、
外挿領域 (例: C4 が 30pF 以上) に引き寄せられて範囲を誤るため、この方式にしている。

初めて読む人向けのたとえ:
  広い山 (0.25〜50) の中で宝 (仕様を満たす値) を探すとき、いきなり全体を探すと時間が足りない。
  そこで、まず1部品ずつ「この部品だけ動かすと、どこが一番良いか」を調べて当たりを付け、
  その周りの「十分に良い区間」だけを Optuna に探させる。

    python コード/optimizer/search_range.py            # 既定目標での範囲を表示
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config as cfg

# 走査する値の並び。geomspace は「対数等間隔」(0.25, 0.26, … 48, 50 のように、小さい値ほど細かく刻む)。
# 部品の値は 1pF と 2pF の差が大きく、40pF と 41pF の差は小さいので、等比で刻むのが自然
GRID = np.unique(np.round(np.geomspace(*cfg.FULL_SWEEP_RANGE, cfg.AUTO_RANGE_GRID_POINTS), 3))
VTUNE_STEP = 0.1  # 範囲決めの走査は粗くてよい (探索本体は cfg.VTUNE_STEP_SEARCH)


@dataclass
class RangeResult:
    """auto_ranges() の結果。"""
    ranges: dict[str, tuple[float, float]]                 # 部品ごとの探索範囲
    anchor: dict[str, float]                               # 走査で見つけた起点 (範囲の中にある最良点)
    anchor_violation: float                                # 起点での違反量 (0なら起点だけで仕様を満たす)
    profiles: dict[str, pd.DataFrame] = field(default_factory=dict)  # 部品ごとの走査結果 (値, 違反量)


def _violation(err: np.ndarray, gain: np.ndarray, img: np.ndarray, spec) -> np.ndarray:
    """違反量 = 仕様に足りない量の合計 (0 なら仕様を満たす)。

    単位の違う量 (MHz と dB) を足すため、それぞれ AUTO_RANGE_SCALE で割ってそろえる。
    np.maximum(x, 0) は「マイナス (= 余裕がある) なら 0 にする」の意味。
    """
    sc = cfg.AUTO_RANGE_SCALE
    return (np.maximum(err - spec.tolerance_mhz, 0) / sc["err"]
            + np.maximum(spec.gain_min_db - gain, 0) / sc["gain"]
            + np.maximum(spec.img_min_db - img, 0) / sc["img"])


def scan(surrogate, base: dict[str, float], ref: str, targets_mhz: list[float], spec,
         values: np.ndarray = GRID) -> np.ndarray:
    """base のうち ref だけを values に変え、各値での違反量を返す (VTUNEは各値で走査して合わせ込む)。"""
    vt = np.arange(cfg.VTUNE_RANGE[0], cfg.VTUNE_RANGE[1] + VTUNE_STEP / 2, VTUNE_STEP)  # VTUNE の並び
    # 「部品の値 × VTUNE」の全組み合わせを1つの表にして、まとめて1回で予測する (1行ずつ予測するより速い)
    rows = pd.DataFrame([{**cfg.BASE_PARAMS, **base, ref: v} for v in values])
    rows = rows.loc[rows.index.repeat(len(vt))].reset_index(drop=True)  # 各行を VTUNE の数だけ複製
    rows["VTUNE12"] = np.tile(vt, len(values))  # 複製した行に VTUNE を順に入れる
    pred = surrogate.predict(rows.to_dict("records"))
    # 予測を「行 = 部品の値、列 = VTUNE」の2次元の表に並べ直す
    f = pred["fpeak"].to_numpy().reshape(len(values), len(vt))
    gain = pred["gain"].to_numpy().reshape(len(values), len(vt))
    img = pred["img"].to_numpy().reshape(len(values), len(vt))

    # 部品の値ごとに、3点の中で一番悪い誤差・gain・img を求める (inf = 無限大。最初は「まだ何も無い」の意味)
    err = np.zeros(len(values))
    min_gain = np.full(len(values), np.inf)
    min_img = np.full(len(values), np.inf)
    idx = np.arange(len(values))
    for t in targets_mhz:  # optimizer.evaluate と同じく、各目標に最も近いVTUNEを選ぶ
        pick = np.abs(f - t).argmin(axis=1)
        err = np.maximum(err, np.abs(f[idx, pick] - t))
        min_gain = np.minimum(min_gain, gain[idx, pick])
        min_img = np.minimum(min_img, img[idx, pick])
    return _violation(err, min_gain, min_img, spec)


def auto_ranges(surrogate, parts: list[str], targets_mhz: list[float], spec,
                passes: int = cfg.AUTO_RANGE_PASSES, delta: float = cfg.AUTO_RANGE_DELTA) -> RangeResult:
    """選んだ部品の探索範囲を、目標 targets_mhz と仕様 spec に合わせて決める。"""
    # 周波数 (fpeak) によく効く部品から順に動かす (先に周波数を合わせ、残りで gain / img を整えるため)
    order = sorted(parts, key=lambda r: -float(surrogate.shares.loc[r, "fpeak"]))
    # 手順1: 起点 (anchor) は公称値から始める
    anchor = {ref: float(cfg.BASE_PARAMS[ref]) for ref in parts}
    # 手順2: 1部品ずつ動かして、違反量が一番小さい値に起点を移す。これを passes 周くり返す
    for _ in range(passes):
        for ref in order:
            v = scan(surrogate, anchor, ref, targets_mhz, spec)
            anchor[ref] = float(GRID[v.argmin()])

    # 手順3: 最後の起点の周りで、「十分に良い (違反量が起点 + delta 以下)」区間を部品ごとに求める
    ranges, profiles, best = {}, {}, np.inf
    for ref in order:
        v = scan(surrogate, anchor, ref, targets_mhz, spec)
        i = int(np.abs(GRID - anchor[ref]).argmin())  # 起点が GRID の何番目か
        best = min(best, float(v[i]))
        ok = v <= v[i] + delta  # 各値が「十分に良い」か (True / False の並び)
        # 起点から左右へ、「十分に良い」が続く限り広げる
        a = b = i
        while a > 0 and ok[a - 1]:
            a -= 1
        while b < len(GRID) - 1 and ok[b + 1]:
            b += 1
        # 両端に1つ分の余裕を足して範囲にする (GRID の端は越えない)
        ranges[ref] = (float(GRID[max(a - 1, 0)]), float(GRID[min(b + 1, len(GRID) - 1)]))
        profiles[ref] = pd.DataFrame({"value": GRID, "violation": v})
    return RangeResult(ranges={ref: ranges[ref] for ref in parts}, anchor=anchor,
                       anchor_violation=best, profiles=profiles)


# 「python search_range.py」と直接実行したときだけ、既定の目標で範囲を決めて表示する
if __name__ == "__main__":
    import time

    import optimizer
    import surrogate as surrogate_module

    model = surrogate_module.load()
    spec = optimizer.Spec()
    parts = model.selection.parts
    targets = cfg.targets_from_band(cfg.DEFAULT_CENTER_MHZ, cfg.DEFAULT_BANDWIDTH_MHZ)
    t0 = time.time()
    res = auto_ranges(model, parts, targets, spec)
    print(f"目標 {targets} MHz、部品 {', '.join(parts)} ({time.time() - t0:.1f}秒)")
    for ref, (lo, hi) in res.ranges.items():
        fixed = cfg.SEARCH_RANGE[ref]
        print(f"  {ref}: {lo:g}〜{hi:g}{cfg.unit_of(ref)}  (起点 {res.anchor[ref]:g}、固定範囲 {fixed[0]:g}〜{fixed[1]:g})")
    print(f"  起点の違反量: {res.anchor_violation:.2f} (0なら起点だけで仕様を満たす)")
