"""SHAP寄与度から、探索する支配的部品を選ぶ。

2025年の実践編で手作業だった「SHAPを計算して上位部品を選ぶ」手順を関数にしたもの。
部品名・目的変数は config.py (REFS / TARGETS) から取るので、回路やデータが変わっても同じ手順で使える。

手順:
  1. 学習済みサロゲートの各モデルで、単一部品スイープの行についてSHAP値を出す
     (LightGBMの pred_contrib=True。shapパッケージは不要)
  2. 目的ごとに |SHAP| の平均を部品間で合計1に正規化し「寄与率」にする (VTUNEは除外)
  3. 目的ごとの上位k部品を出す (狭域マルチスイープで同時に振る部品の候補)
  4. 「各目的の上位kに何回入ったか」が多い順、同数なら寄与率の平均が大きい順に k部品を選ぶ
     (目的の重みは均等で固定。gain・img などはどれも下限を満たす必要があり、どれかを重く見る理由が無いため)

単一部品スイープの行だけを使うのは、狭域マルチスイープの行を含めると、そこで集中的に振った部品の
寄与が大きく出て、前回の選定結果を自己強化してしまうため。

初めて読む人向けのメモ:
  - SHAP (シャップ): 「予測値のうち、どの入力 (部品) がどれだけ効いたか」を数値で分けて示す方法。
    例えば fpeak の予測が公称より 30MHz 低いとき、「L2 で -20MHz、C6 で -8MHz…」のように内訳が出る。
    この絶対値の平均が大きい部品ほど、その性能に強く効く「支配的な部品」と考える。
  - 寄与率: 部品ごとの |SHAP| の平均を、全部品の合計が 1 になるように割ったもの (0.4 なら 4割分効いている)。

    python コード/optimizer/importance.py      # 寄与率の表と選定結果を表示
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config as cfg


def shap_shares(models: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """目的ごとの寄与率 (行=部品、列=目的、各列の合計1) を返す。frame は cfg.FEATURES を含む行。"""
    x = frame[cfg.FEATURES]
    shares = {}
    for target, model in models.items():  # fpeak / gain / img のモデルごとに
        # pred_contrib=True にすると、予測値の代わりに「各入力の寄与 (SHAP値)」が行×列で返る
        contrib = model.predict(x, num_iteration=model.best_iteration, pred_contrib=True)[:, :-1]  # 最終列はバイアス項
        # プラスにもマイナスにも効くので絶対値を取り、全行で平均する。VTUNE は部品ではないので除く
        mean_abs = pd.Series(np.abs(contrib).mean(axis=0), index=cfg.FEATURES).drop("VTUNE12")
        shares[target] = mean_abs / mean_abs.sum()  # 合計が1になるように割る
    return pd.DataFrame(shares)[[t for t in cfg.TARGETS if t in shares]]


# @dataclass: 値を入れておくだけの入れ物クラスを簡単に作る書き方 (__init__ などを自動で作ってくれる)
@dataclass
class Selection:
    """部品選定の結果。"""
    parts: list[str]                     # 選ばれた部品 (重要な順)
    per_target: dict[str, list[str]]     # 目的ごとの上位k部品
    table: pd.DataFrame                  # 寄与率 + 上位k入り回数 + 平均寄与率 (score順)
    k: int


def select_parts(shares: pd.DataFrame, k: int = cfg.SHAP_TOP_K) -> Selection:
    """寄与率の表から k 部品を選ぶ (目的の重みは均等)。"""
    # 目的ごとに、寄与率の大きい順に k 部品 (例: fpeak の上位3部品)
    per_target = {t: list(shares[t].sort_values(ascending=False).index[:k]) for t in shares.columns}
    table = shares.copy()
    # 各部品が「いくつの目的で上位 k に入ったか」(3つの性能すべてに効く部品ほど多い)
    table["topk_count"] = [sum(ref in top for top in per_target.values()) for ref in table.index]
    # 寄与率の平均 (回数が同じときの順位づけに使う)
    table["score"] = shares.mean(axis=1)
    table = table.sort_values(["topk_count", "score"], ascending=False)  # 回数 → score の順に並べ、上から k 個を選ぶ
    return Selection(parts=list(table.index[:k]), per_target=per_target, table=table, k=k)


# 「python importance.py」と直接実行したときだけ、寄与率の表と選定結果を表示する
if __name__ == "__main__":
    import surrogate

    model = surrogate.load()
    sel = model.selection
    print(f"寄与率 (単一部品スイープ {model.importance_rows} 行で評価、各目的の列の合計=1)")
    print(sel.table.head(8).round(3).to_string())
    print()
    for target, top in sel.per_target.items():
        print(f"{target:6s} 上位{sel.k}: {', '.join(top)}")
    print(f"\n選定 ({sel.k}部品): {', '.join(sel.parts)}")
