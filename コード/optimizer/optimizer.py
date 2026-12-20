"""サロゲートモデルに対するOptuna制約付き多目的最適化。

設計上の制約:
  - 探索対象として選んだ部品 (任意個・任意の組み合わせ、既定は L2 / C6 / C4) は **1組だけ** 選ぶ
  - 下限・中心・上限の3周波数には **VTUNEの変更だけ** で合わせ込む
  - 3点すべてで 周波数誤差 <= 許容値、gain >= 下限、img >= 下限 を満たすこと

したがってVTUNEは探索変数ではなく、定数組を決めたあとに走査して解く従属変数として扱う。
Optunaは選んだ部品の定数のみを探索し、上記3つを満たさない解は制約違反として扱う (NSGA-II)。

初めて読む人向けのメモ:
  - Optuna: 値を何度も試し (1回 = trial)、結果を見ながら次に試す値を決めて、良い組み合わせを探すライブラリ。
  - 多目的最適化: 「誤差は小さく・gain は大きく・img は大きく」のように、良さの物差しが複数ある探索。
    どれかを良くすると別のどれかが悪くなることが多いので、1つの正解ではなく「良い候補の集まり」が得られる。
  - NSGA-II: 多目的最適化でよく使う探索方法 (遺伝的アルゴリズム。良い候補を親にして、次の候補を作っていく)。
  - 制約: 「必ず満たすべき条件」。満たさない候補は、どれだけ他が良くても後回しにする。
  - 流れ: optimize() で連続値 (2.37pF のような半端な値も可) のまま探索
          → finalize() で実際に買える値 (E12系列) に丸め、VTUNE を合わせ直す。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
import optuna

import config as cfg

optuna.logging.set_verbosity(optuna.logging.WARNING)  # 試行ごとのログを出さない (警告だけ出す)


# frozen=True: 作った後に値を書き換えられない入れ物にする (Streamlit のキャッシュのキーにも使えるようになる)
@dataclass(frozen=True)
class Spec:
    """設計仕様。すべて「満たすべき条件」として扱う。"""

    tolerance_mhz: float = cfg.DEFAULT_TOLERANCE_MHZ  # 目標周波数からのずれの許容値 [MHz]
    gain_min_db: float = cfg.GAIN_MIN_DB              # gain の下限 [dB]
    img_min_db: float = cfg.IMG_MIN_DB                # イメージ抑圧の下限 [dB]


@dataclass
class Design:
    """1組の部品定数と、VTUNEだけで合わせ込んだ各周波数での特性。"""

    # 以下のリストは、どれも目標の点 (下限・中心・上限) の順に並ぶ
    parts: dict[str, float]      # 探索した部品の定数 (例: {"L2": 22.0, "C6": 8.2})
    targets_mhz: list[float]     # 目標周波数
    vtunes: list[float]          # 各目標に合わせ込んだ VTUNE [V]
    freqs_mhz: list[float]       # その VTUNE での予測 fpeak [MHz]
    gains: list[float]           # その VTUNE での予測 gain [dB]
    imgs: list[float]            # その VTUNE での予測 img [dB]
    tune_min_mhz: float          # VTUNE を全範囲動かしたときの fpeak の最小
    tune_max_mhz: float          # 同じく最大
    score: float = 0.0           # 重み付きの点数 (_rank() が書き込む)

    # @property: メソッドを「design.errors」のように、かっこ無しの値として読めるようにする書き方
    @property
    def errors(self) -> list[float]:
        """各目標周波数からのずれ [MHz] (絶対値)。"""
        return [abs(f - t) for f, t in zip(self.freqs_mhz, self.targets_mhz)]

    @property
    def max_error(self) -> float:
        """3点のうち一番大きいずれ (一番悪い点で判定する)。"""
        return float(max(self.errors))

    @property
    def min_gain(self) -> float:
        """3点のうち一番小さい gain。"""
        return float(min(self.gains))

    @property
    def min_img(self) -> float:
        """3点のうち一番小さい img。"""
        return float(min(self.imgs))

    @property
    def tuning_span_mhz(self) -> float:
        """VTUNE全域で動かせるfpeakの幅。要求帯域幅より広い必要がある。"""
        return self.tune_max_mhz - self.tune_min_mhz

    @property
    def required_span_mhz(self) -> float:
        """要求帯域幅 (目標の最大 - 最小)。"""
        return max(self.targets_mhz) - min(self.targets_mhz)

    @property
    def covers_band(self) -> bool:
        """VTUNE で動かせる周波数の範囲が、要求帯域を含んでいるか。"""
        return self.tune_min_mhz <= min(self.targets_mhz) and self.tune_max_mhz >= max(self.targets_mhz)

    @property
    def vtune_monotonic(self) -> bool:
        """周波数が高いほどVTUNEも高い、という物理的に素直な並びになっているか。"""
        return all(a < b for a, b in zip(self.vtunes, self.vtunes[1:]))

    def violations(self, spec: Spec) -> list[float]:
        """Optunaの制約値 (0以下なら制約を満たす)。"""
        # どれも「足りない量」。例えば gain 下限 5dB で実際 3dB なら 5 - 3 = 2 (2dB 足りない)
        return [
            self.max_error - spec.tolerance_mhz,
            spec.gain_min_db - self.min_gain,
            spec.img_min_db - self.min_img,
        ]

    def feasible(self, spec: Spec) -> bool:
        """3つの制約をすべて満たしているか。"""
        return all(v <= 0 for v in self.violations(spec))

    def unmet(self, spec: Spec) -> list[str]:
        """満たしていない項目の名前 (画面の「仕様未達: …」に出す)。"""
        labels = ["周波数誤差", "ゲイン", "イメージ抑圧"]
        return [name for name, v in zip(labels, self.violations(spec)) if v > 0]


@dataclass
class Result:
    """optimize() の結果。candidates は良い順に並んだ候補で、先頭が最良解。"""
    targets_mhz: list[float]
    spec: Spec
    search_space: dict[str, tuple[float, float]]
    candidates: list[Design] = field(default_factory=list)
    n_feasible: int = 0

    @property
    def best(self) -> Design:
        return self.candidates[0]


CONSTRAINT_NAMES = ["error", "gain", "img"]  # Design.violations() の並び


def _vtune_grid(step: float) -> np.ndarray:
    """VTUNE の範囲を step [V] 刻みで並べた配列 (例: 0.5, 0.55, 0.6, … 4.5)。"""
    lo, hi = cfg.VTUNE_RANGE
    return np.arange(lo, hi + step / 2, step)


def evaluate(
    surrogate,
    parts: dict[str, float],
    targets_mhz: list[float],
    step: float = cfg.VTUNE_STEP_SEARCH,
) -> Design:
    """定数を固定し、VTUNEを走査して各目標周波数に最も近い動作点を選ぶ。"""
    grid = _vtune_grid(step)
    # 部品定数は固定 (探索しない部品は公称値、探索中の部品は parts の値) のまま、VTUNE だけを変えて全部予測する
    pred = surrogate.predict([dict(cfg.BASE_PARAMS, **parts, VTUNE12=v) for v in grid])
    fpeak = pred["fpeak"].to_numpy()

    # 目標ごとに、fpeak が一番近くなる VTUNE の位置 (argmin = 最小値の場所) を選ぶ
    picks = [int(np.abs(fpeak - t).argmin()) for t in targets_mhz]
    return Design(
        parts=dict(parts),
        targets_mhz=list(targets_mhz),
        vtunes=[float(grid[i]) for i in picks],
        freqs_mhz=[float(fpeak[i]) for i in picks],
        gains=[float(pred["gain"].iloc[i]) for i in picks],
        imgs=[float(pred["img"].iloc[i]) for i in picks],
        tune_min_mhz=float(fpeak.min()),
        tune_max_mhz=float(fpeak.max()),
    )


def _rank(candidates: list[Design], spec: Spec) -> tuple[list[Design], int]:
    """制約を満たす解を点数の高い順に並べる。満たす解が無ければ違反量の小さい順。"""
    feasible = [c for c in candidates if c.feasible(spec)]
    if not feasible:
        # 1つも満たさないとき: 「足りない量」の合計が小さい (惜しい) 順に並べる
        ordered = sorted(candidates, key=lambda c: sum(max(v, 0) for v in c.violations(spec)))
        return ordered, 0

    weights = cfg.SCORE_WEIGHTS

    def normalize(values: list[float]) -> np.ndarray:
        """値を 0〜1 にそろえる (dB と MHz のように単位の違う値を、同じ物差しで足せるようにする)。"""
        arr = np.asarray(values, dtype=float)
        span = arr.max() - arr.min()
        return np.zeros_like(arr) if span == 0 else (arr - arr.min()) / span

    gain = normalize([c.min_gain for c in feasible])
    img = normalize([c.min_img for c in feasible])
    err = normalize([c.max_error for c in feasible])

    # 点数 = gain と img は大きいほど加点、誤差は大きいほど減点
    for c, g, i, e in zip(feasible, gain, img, err):
        c.score = weights["gain"] * g + weights["img"] * i - weights["err"] * e
    return sorted(feasible, key=lambda c: c.score, reverse=True), len(feasible)


def optimize(
    surrogate,
    targets_mhz: list[float] | None = None,
    spec: Spec | None = None,
    parts: list[str] | None = None,
    n_trials: int = 200,
    seed: int = 42,
    ranges: dict[str, tuple[float, float]] | None = None,
) -> Result:
    """部品定数を1組だけ選ぶ制約付き多目的最適化を実行する。

    ranges は部品ごとの探索範囲 (下限, 上限)。自動範囲 (search_range.py) などで範囲を決めた部品だけ渡せばよく、
    渡さなかった部品は cfg.SEARCH_RANGE の既定範囲で探索する。
    """
    # 引数を省略したときの既定値 (「A or B」は A が空や None なら B を使う、という書き方)
    targets_mhz = targets_mhz or cfg.targets_from_band(cfg.DEFAULT_CENTER_MHZ, cfg.DEFAULT_BANDWIDTH_MHZ)
    spec = spec or Spec()
    parts = parts or list(cfg.TUNED_PARTS)
    ranges = ranges or {}
    # 部品ごとの探索範囲を決める (渡された範囲があればそれ、無ければ config の既定範囲)
    space = {ref: tuple(float(v) for v in ranges.get(ref, cfg.SEARCH_RANGE[ref])) for ref in parts}
    for ref, (lo, hi) in space.items():
        if not lo < hi:
            raise ValueError(f"{ref} の探索範囲が不正です: [{lo}, {hi}]")

    # objective: Optuna が1回試すたびに呼ぶ関数。「この値を試して」と trial が渡され、結果を返す
    def objective(trial: optuna.Trial):
        # 各部品の値を、範囲の中から Optuna に選んでもらう
        values = {ref: trial.suggest_float(ref, lo, hi) for ref, (lo, hi) in space.items()}
        design = evaluate(surrogate, values, targets_mhz)  # その定数で VTUNE を合わせ込んで性能を予測
        trial.set_user_attr("design", design)  # 後で結果を取り出せるように、試行に設計案を貼り付けておく
        for name, value in zip(CONSTRAINT_NAMES, design.violations(spec)):
            trial.set_constraint(name, value)  # 0以下なら充足 (Optuna 5 以降の制約API)
        # 3つの物差しを返す (下の directions と同じ順: 誤差は小さく・gain は大きく・img は大きく)
        return design.max_error, design.min_gain, design.min_img

    # study: 1回の探索全体。seed を固定しているので、同じ条件なら毎回同じ結果になる
    study = optuna.create_study(
        directions=["minimize", "maximize", "maximize"],
        sampler=optuna.samplers.NSGAIISampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials)  # ここで n_trials 回試す

    # 全試行の設計案を取り出し、良い順に並べる (画面の散布図用に最大200件を返す)
    designs = [t.user_attrs["design"] for t in study.trials if "design" in t.user_attrs]
    ranked, n_feasible = _rank(designs, spec)
    return Result(targets_mhz=targets_mhz, spec=spec, search_space=space,
                  candidates=ranked[:200], n_feasible=n_feasible)


def e12_choices(ref: str) -> list[float]:
    """実在する部品値 (E12系列、コンデンサは10pF以下に限り1pFステップも可)。"""
    # E12系列 × 1, 10, 100 (例: 2.2, 22, 220)。{ } は重複を持たない集合
    choices = {s * 10 ** k for k in (0, 1, 2) for s in cfg.E12_SERIES}
    if ref.startswith("C"):
        # 小さいコンデンサは 1pF 刻みの部品も手に入るので、1〜10pF を候補に足す
        choices |= {float(v) for v in range(1, 11)}
    return sorted(choices)


def snap_to_e12(ref: str, value: float, count: int = 1) -> list[float]:
    """value に近い実在部品値を近い順に count 個返す。"""
    return sorted(e12_choices(ref), key=lambda c: abs(c - value))[:count]


def finalize(
    surrogate,
    design: Design,
    spec: Spec,
    neighbors: int = 3,
    max_combos: int = 5000,
) -> Design:
    """連続値をE12系列に置き換える。

    部品ごとに独立に丸めると制約を外すことがあるため、近傍候補の組み合わせを総当たりし、
    細かい刻みでVTUNEを取り直した上で、制約を満たすものから最良を選ぶ。
    組み合わせ数は neighbors ** 部品数 で増えるため、選んだ部品が多いときは
    総当たり件数が max_combos を超えないように近傍数を自動的に減らす (最低1)。
    """
    refs = list(design.parts)
    # 部品ごとの候補数 (例: 3部品・近傍3個なら 3×3×3 = 27通り)。多すぎる場合は減らす
    eff_neighbors = min(neighbors, max(1, int(max_combos ** (1 / len(refs)))))
    # 部品ごとに、連続値に近い実在の値の候補 (例: L2 = 21.3 → [22, 18, 27])
    grids = [snap_to_e12(ref, design.parts[ref], eff_neighbors) for ref in refs]
    # product: 候補の全組み合わせ。それぞれ細かい刻みで VTUNE を合わせ直して評価する
    combos = [
        evaluate(surrogate, dict(zip(refs, values)), design.targets_mhz, step=cfg.VTUNE_STEP_FINAL)
        for values in product(*grids)
    ]
    return _rank(combos, spec)[0][0]  # 並べた先頭 (最良) を返す


# 「python optimizer.py」と直接実行したときだけ、既定の目標で探索して結果を表示する (画面を使わない確認用)
#   --fixed : 自動範囲を使わず、config.py の固定範囲で探索する (比較用)
if __name__ == "__main__":
    import argparse

    import surrogate as surrogate_module

    parser = argparse.ArgumentParser(description="既定目標で制約付き最適化をコンソールで実行する")
    parser.add_argument("--fixed", action="store_true",
                        help="自動範囲 (search_range.py) を使わず、固定の config.SEARCH_RANGE で探索する")
    args = parser.parse_args()

    model = surrogate_module.load()
    spec = Spec()
    targets = cfg.targets_from_band(cfg.DEFAULT_CENTER_MHZ, cfg.DEFAULT_BANDWIDTH_MHZ)
    print(f"目標: {targets} MHz (帯域幅 {targets[-1] - targets[0]:g}MHz)")
    print(f"仕様: 誤差<={spec.tolerance_mhz}MHz, gain>={spec.gain_min_db}dB, img>={spec.img_min_db}dB\n")

    import search_range

    parts = model.selection.parts
    print(f"探索部品 (SHAP寄与率から自動選定): {', '.join(parts)}")
    if args.fixed:
        ranges = None  # optimize() が config.SEARCH_RANGE を使う
        print("探索範囲の決め方: 固定範囲 (config.SEARCH_RANGE)")
    else:
        auto = search_range.auto_ranges(model, parts, targets, spec)
        ranges = auto.ranges
        print("探索範囲の決め方: 自動範囲 (起点 "
              + ", ".join(f"{ref}={v:.3g}" for ref, v in auto.anchor.items()) + ")")

    result = optimize(model, targets, spec, parts=parts, n_trials=200, ranges=ranges)
    print("探索範囲: " + ", ".join(f"{r}∈[{lo:g}, {hi:g}]" for r, (lo, hi) in result.search_space.items()))
    print(f"制約を満たす解: {result.n_feasible} 件")

    # 丸める前 (連続値) と丸めた後 (E12系列) の結果を並べて表示する
    for title, design in [("連続値", result.best), ("E12系列", finalize(model, result.best, spec))]:
        parts = ", ".join(f"{k}={v:g}{cfg.unit_of(k)}" for k, v in design.parts.items())
        status = "OK" if design.feasible(spec) else "NG: " + ", ".join(design.unmet(spec))
        print(f"\n[{title}] {parts}  -> {status}")
        print(f"  VTUNE可変範囲: {design.tune_min_mhz:.1f} 〜 {design.tune_max_mhz:.1f} MHz "
              f"(幅 {design.tuning_span_mhz:.1f}MHz / 要求 {design.required_span_mhz:g}MHz)")
        for t, f, v, g, i in zip(design.targets_mhz, design.freqs_mhz, design.vtunes, design.gains, design.imgs):
            print(f"    {t:6.1f}MHz -> {f:7.1f}MHz (err {abs(f - t):4.1f})  VTUNE={v:.2f}V  "
                  f"gain={g:5.1f}dB  img={i:5.1f}dB")
