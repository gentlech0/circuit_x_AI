"""ADSシミュレーション結果からLightGBMサロゲートモデルを学習・推論する。

単一部品フルレンジスイープ (データ/csv/ADS_out.csv) に、支配的3部品を公称値近傍で同時に振った
狭域マルチスイープ (データ/csv/01〜09_*_out.csv) を足し合わせ、fpeak / gain / img の3モデルを作る。
fpeak のみ桁が大きく学習が不安定になるため log スケールで学習する。
学習後に、単一部品スイープの行でSHAP寄与率を計算して一緒に保存する (部品の選定は importance.py)。

初めて読む人向けのメモ:
  - サロゲートモデル: 時間のかかる回路シミュレーション (ADS) の「代わり」に、結果を一瞬で予測する機械学習モデル。
    入力は部品16個の定数 + VTUNE、出力は fpeak (中心周波数)・gain (利得)・img (イメージ抑圧)。
  - LightGBM: 決定木 (「C5 が 10 より大きいか?」のような分岐) をたくさん組み合わせて予測するライブラリ。
    表形式のデータに強く、学習も速い。
  - 流れ: CSV を読む → 1つの表にまとめる (build_dataset) → 出力ごとにモデルを学習 (train)
    → ファイルに保存 (build) → 後で読み込んで予測に使う (load → Surrogate.predict)。

    python コード/optimizer/surrogate.py      # 学習して保存 (Dify への登録も設定していれば行う)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg
import importance

# 学習したモデルの保存先 (joblib は Python のオブジェクトをそのままファイルに保存する形式)
MODEL_FILE = cfg.MODEL_DIR / "surrogate.joblib"

# LightGBM の学習の設定
#   objective "regression": 数値を予測する (分類ではない)
#   metric "mae": 予測の外れ具合を「誤差の絶対値の平均」で測る
#   learning_rate: 1回の学習でどれだけ修正するか (小さいほどゆっくり・丁寧に学ぶ)
#   random_state: 乱数の種。同じ値なら何度学習しても同じ結果になる
#   verbose -1: 途中経過を表示しない
LGBM_PARAMS = {
    "objective": "regression",
    "metric": "mae",
    "boosting_type": "gbdt",
    "learning_rate": 0.01,
    "random_state": 42,
    "verbose": -1,
}


def _with_nominal_columns(df: pd.DataFrame) -> pd.DataFrame:
    """全部品の列を足し、公称値 (BASE_PARAMS) で埋める。動かした部品の列は呼び出し側で上書きする。"""
    for ref, value in cfg.BASE_PARAMS.items():
        df[ref] = float(value)
    return df


def _load_single() -> pd.DataFrame:
    """単体特性解析の CSV を読み、1行 = 部品16個の定数 + VTUNE + 性能 の形に直す。"""
    # 元の CSV は「どの部品を (Ref) いくつにしたか (Val)」の2列で書かれている
    df = pd.read_csv(cfg.SINGLE_CSV)
    df = df.rename(columns={"Unnamed: 0": "Ref"}).drop(columns=["Unnamed: 0.1"])  # 名前の無い列を整理
    df = _with_nominal_columns(df)  # まず全部品を公称値にして
    for ref in cfg.REFS:
        df.loc[df["Ref"] == ref, ref] = df["Val"]  # 動かした部品の列だけ、その行の値 (Val) に置き換える
    return df.drop(columns=["Ref", "Val"])


def _load_multi() -> pd.DataFrame:
    """狭域マルチスイープ (3部品を同時に動かした) の CSV 9本を読み、_load_single() と同じ形に直す。"""
    frames = []
    for group in cfg.MULTI_GROUPS.values():  # fpeak / gain / img の3グループ
        # 1グループ = 3本の CSV (下限・中心・上限の周波数付近) を縦につなげる
        part = pd.concat(
            [pd.read_csv(cfg.MULTI_DIR / name) for name in group["files"]],
            ignore_index=True,
        )
        part = part.rename(columns={"T12": "VTUNE12"})  # 列名をそろえる
        part = _with_nominal_columns(part)
        # CSV の Val1/Val2/Val3 が、どの部品の値かは config.py の MULTI_GROUPS に書いてある
        for i, ref in enumerate(group["val_refs"], start=1):
            part[ref] = part[f"Val{i}"]
        frames.append(part.drop(columns=["Unnamed: 0", "Val1", "Val2", "Val3"]))
    return pd.concat(frames, ignore_index=True)


def build_single_dataset() -> pd.DataFrame:
    """単一部品スイープだけの行 (SHAP寄与率の評価に使う)。"""
    return _load_single()[cfg.FEATURES + cfg.TARGETS].apply(pd.to_numeric, errors="coerce")


def compute_importance(models: dict) -> dict:
    """単一部品スイープの行で目的ごとのSHAP寄与率を計算する (joblibに保存する形)。"""
    single = build_single_dataset().dropna(subset=cfg.FEATURES)
    return {"shares": importance.shap_shares(models, single).to_dict(), "rows": len(single)}


def build_dataset() -> pd.DataFrame:
    """学習に使う表を作る (単体スイープ + マルチスイープを縦につなげ、必要な列だけ数値にして残す)。"""
    # errors="coerce": 数値にできない値は NaN (欠損) にする。欠損の行は train() で取り除く
    df = pd.concat([_load_single(), _load_multi()], ignore_index=True)
    return df[cfg.FEATURES + cfg.TARGETS].apply(pd.to_numeric, errors="coerce")


def train(progress=None) -> dict:
    """3つのLightGBMモデルを学習して返す。progress は (target, 進捗率) を受けるコールバック。"""
    # 重いライブラリは、学習するときだけ読み込む (アプリの起動を速くするため)
    import lightgbm as lgb
    from sklearn.model_selection import KFold

    df = build_dataset()
    models, metrics = {}, {}  # 出力ごとのモデルと、その精度

    for i, target in enumerate(cfg.TARGETS):  # fpeak → gain → img の順に、1つずつ別のモデルを学習する
        frame = df[cfg.FEATURES + [target]].dropna().reset_index(drop=True)  # 欠損のある行を除く
        # fpeak は Hz 単位で数億と桁が大きいので、log を取ってから学習する (予測後に exp で戻す)
        y = np.log(frame[target]) if target == "fpeak" else frame[target]

        # 実践編②と同じく、代表Fold (5分割の1つ目) のモデルを推論に使う
        # データを5つに分け、4つで学習・残り1つで答え合わせ (検証) をする
        train_idx, valid_idx = next(iter(KFold(5, shuffle=True, random_state=42).split(frame)))
        train_set = lgb.Dataset(frame.loc[train_idx, cfg.FEATURES], y[train_idx])
        valid_set = lgb.Dataset(frame.loc[valid_idx, cfg.FEATURES], y[valid_idx], reference=train_set)

        # 最大2000回まで木を足していく。検証データでの誤差が100回続けて良くならなければ、
        # そこで打ち切る (early stopping。学習データに合わせすぎる「過学習」を防ぐ)
        booster = lgb.train(
            LGBM_PARAMS,
            train_set,
            num_boost_round=2000,
            valid_sets=[valid_set],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        models[target] = booster
        metrics[target] = {
            "mae": float(booster.best_score["valid_0"]["l1"]),
            "iterations": booster.best_iteration,
            "rows": len(frame),
        }
        if progress:  # 画面の進み具合のバーを進める (app.py から渡される)
            progress(target, (i + 1) / len(cfg.TARGETS))

    return {"models": models, "metrics": metrics, "importance": compute_importance(models)}


def load(force_retrain: bool = False) -> "Surrogate":
    """保存済みのモデルを読み込む。ファイルが無い・force_retrain=True なら学習して保存する。"""
    import joblib

    if MODEL_FILE.exists() and not force_retrain:
        bundle = joblib.load(MODEL_FILE)
        if "importance" not in bundle:  # SHAP寄与率を持たない古いjoblib: 計算して保存し直す (再学習はしない)
            bundle["importance"] = compute_importance(bundle["models"])
            joblib.dump(bundle, MODEL_FILE)
        return Surrogate(**bundle)

    return build()


def build(progress=None) -> "Surrogate":
    """学習して models/surrogate.joblib に保存する。progress は train() にそのまま渡す。"""
    import joblib

    bundle = train(progress)
    cfg.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # 途中で止まっても前のモデルが壊れないように、別名で書いてから置き換える
    temp = MODEL_FILE.with_suffix(".tmp")
    joblib.dump(bundle, temp)
    temp.replace(MODEL_FILE)
    model = Surrogate(**bundle)
    model.trained = True
    return model


class Surrogate:
    """学習済み3モデルをまとめて推論するラッパー。"""

    def __init__(self, models: dict, metrics: dict, importance: dict):
        self.models = models
        self.metrics = metrics
        self.shares = pd.DataFrame(importance["shares"])  # 行=部品、列=目的の SHAP寄与率
        self.importance_rows = importance["rows"]
        self.trained = False  # この読み込みで学習したか (学習したときは呼び出し側がナレッジを登録し直す)

    def select_parts(self, k: int = cfg.SHAP_TOP_K) -> "importance.Selection":
        """SHAP寄与率から探索する k 部品を選ぶ (importance.select_parts)。"""
        return importance.select_parts(self.shares, k)

    @property
    def selection(self) -> "importance.Selection":
        """既定の選定 (cfg.SHAP_TOP_K 部品)。"""
        return self.select_parts()

    def predict(self, rows: list[dict]) -> pd.DataFrame:
        """部品定数 + VTUNE12 の辞書リストから fpeak[MHz] / gain[dB] / img[dB] を予測する。"""
        x = pd.DataFrame(rows)[cfg.FEATURES]  # 学習時と同じ列の順に並べる
        # 3つのモデルでそれぞれ予測する (best_iteration = early stopping で一番良かった回数の木まで使う)
        out = pd.DataFrame(
            {target: model.predict(x, num_iteration=model.best_iteration)
             for target, model in self.models.items()}
        )
        out["fpeak"] = np.exp(out["fpeak"]) / 1e6  # log で学習したので exp で戻し、Hz → MHz にする
        return out


# ここから下は「python surrogate.py」と直接実行したときだけ動く (他のファイルから import したときは動かない)
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="サロゲートモデルを学習して models/surrogate.joblib に保存する")
    parser.add_argument("--no-sync", action="store_true", help="学習だけ行い、傾向カードを Dify に登録しない")
    args = parser.parse_args()

    surrogate = load(force_retrain=True)  # 必ず学習し直す
    # 精度 (MAE = 平均の外れ量。fpeak は log の単位) と、使った木の数・行数を表示する
    for target, m in surrogate.metrics.items():
        print(f"{target:6s} MAE={m['mae']:.4f}  iters={m['iterations']}  rows={m['rows']}")
    print(f"SHAP選定 ({cfg.SHAP_TOP_K}部品): {', '.join(surrogate.selection.parts)}  (詳細: python コード/optimizer/importance.py)")
    base = dict(cfg.BASE_PARAMS, VTUNE12=2.5)  # 試しに公称値・VTUNE 2.5V で予測してみる
    print(surrogate.predict([base]).round(2).to_string(index=False))
    print(f"保存しました: {MODEL_FILE}")
    if args.no_sync:
        raise SystemExit(0)

    # 学習し直したので、部品傾向カードを作り直して Dify のナレッジに登録する (未設定なら何もしない)
    from dotenv import load_dotenv

    import knowledge_sync

    load_dotenv(cfg.ROOT_DIR / ".env")
    print(knowledge_sync.format_report(knowledge_sync.sync()))
