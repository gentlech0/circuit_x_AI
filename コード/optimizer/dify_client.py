"""Dify Chat API クライアント。

2つのDifyアプリを呼び分ける。アプリ (app.py) では設計チャットフローが必須で、check_keys() で
APIキーを確認できないと設計タブから探索に進めない。熟練者ナレッジは別タブで、キーが無くても設計はできる。
探索する部品と範囲は LLM に決めさせない (2026-12-04 に探索計画アプリを削除)。部品は画面で選び、
範囲は search_range.py がサロゲートで走査して決める (1_プロジェクト概要.md §3.5)。

- 設計チャットフロー (DIFY_API_KEY, dify/design_chatflow.yml):
  発話の意図を振り分け、応答JSONの action で処理を切り替える。
  action=optimize: 中心周波数・帯域幅・ゲイン/イメージ抑圧の下限・許容誤差・試行回数がそろった
  (アプリは条件を表示し、ユーザーの確認を取ってから探索する)。
  action=clarify: 必須の条件 (目標周波数) が足りないので聞き返す。
  同じ会話 (conversation_id) の中で前の入力・差分の指示と合わせる。
  action=chat: 質問への回答 (部品傾向カード PART-* だけを根拠にし、示せない回答は表示しない)。action=knowledge: 経験ノウハウの質問なので熟練者ナレッジへ案内。
  extract() はそれぞれ Instruction / Clarification / Reply を返す。
  未設定・接続失敗・JSON解析失敗は DifyError を送出する (正規表現などでの抽出には切り替えない)。
- 熟練者ナレッジ (DIFY_KNOWLEDGE_API_KEY, dify/expert_knowledge_chatflow.yml):
  経験カード (EXP-xx) を検索し、カードID・確度・元資料を付けて答える。社内のノウハウを扱えるよう
  別アプリで (社外に出せない場合はローカルLLMに差し替える)、接続先も DIFY_KNOWLEDGE_API_BASE で分けられる (未設定なら DIFY_API_BASE)。
  ask_knowledge() は KnowledgeAnswer を返し、失敗は DifyError を送出する。

初めて読む人向けのメモ:
  - Dify の Chat API: 「質問文 (query)」と「会話の ID (conversation_id)」を送ると、アプリの回答 (answer) が返る。
    同じ会話の ID を送り続けると、Dify 側は前のやり取りを覚えたまま答える。
  - このアプリの Dify は、回答を「文章」ではなく「JSON」(プログラムで読める決まった形の文字列) で返すように作ってある。
    例: {"action": "optimize", "center_mhz": 485, "bandwidth_mhz": 70, ...}
    _parse_answer() で JSON を取り出し、action の値で処理を分ける。
  - LLM の返事は間違えたり形が崩れたりすることがある。そのため、受け取った値はそのまま信じずに検査する
    (check_knowledge())。
  - ファイルの並び: 例外とデータの入れ物 → 回答の検査 → 目標周波数の決め方 → DifyClient 本体
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import requests

import config as cfg

DEFAULT_API_BASE = "https://api.dify.ai/v1"  # Dify のクラウド版の API の場所 (.env の DIFY_API_BASE で変えられる)
TIMEOUT_SEC = 30  # 返事を待つ上限 (秒)。これを過ぎたら接続エラーとして扱う
KNOWLEDGE_TIMEOUT_SEC = 90  # 熟練者ナレッジはナレッジ検索 + LLM なので、条件抽出より時間がかかる


# 自分で作った例外 (エラーの種類)。「raise DifyError(...)」で投げ、呼び出し側は「except DifyError」で受け止める
class DifyError(RuntimeError):
    """Dify の条件抽出が使えない (未設定・接続失敗・応答の解析失敗)。探索はしない。"""

    def __init__(self, message: str, reply: str = ""):
        super().__init__(message)
        self.reply = reply  # Dify の生の応答やエラーの詳しい内容 (画面の「Difyからの応答 / エラー」に出す)


@dataclass
class Instruction:
    """チャットから読み取った設計条件。"""

    targets_mhz: list[float]                          # 目標周波数 (下限・中心・上限の3点)
    n_trials: int = 200                               # Optuna の試行回数
    tolerance_mhz: float = cfg.DEFAULT_TOLERANCE_MHZ  # 許容誤差 [MHz]
    gain_min_db: float = cfg.GAIN_MIN_DB              # gain の下限 [dB]
    img_min_db: float = cfg.IMG_MIN_DB                # img の下限 [dB]
    source: str = "dify"                              # 条件の出どころ (dify / dify + 画面で修正)
    reply: str = ""                                   # Dify の返事の文章
    conversation_id: str = ""                         # Dify の会話 ID
    defaulted: list[str] = field(default_factory=list)  # 指定が無く既定値にした項目 (tolerance_mhz, n_trials)
    updated: list[str] = field(default_factory=list)    # 今回の発話で値が変わった項目 (差分の指示)
    raw: dict = field(default_factory=dict)             # Dify から受け取った JSON そのもの (確認用)

    @property
    def center_mhz(self) -> float:
        """中心周波数 = 下限と上限の真ん中。"""
        return (min(self.targets_mhz) + max(self.targets_mhz)) / 2

    @property
    def bandwidth_mhz(self) -> float:
        """帯域幅 = 上限 - 下限。"""
        return max(self.targets_mhz) - min(self.targets_mhz)


@dataclass
class Clarification:
    """必須の条件が足りないときの Dify の聞き返し。探索はせず、message を見せて次の入力を待つ。"""

    message: str                                     # 聞き返しの文章 (例: 「ゲインの下限を教えてください」)
    missing: list[str] = field(default_factory=list)  # 足りない項目
    known: dict = field(default_factory=dict)         # ここまでに分かっている条件
    conversation_id: str = ""


@dataclass
class Reply:
    """探索しない応答 (action=chat: 質問への回答 / action=knowledge: 熟練者ナレッジへの案内)。"""

    action: str   # "chat" か "knowledge"
    message: str  # 画面に出す文章
    conversation_id: str = ""
    answer: "KnowledgeAnswer | None" = None  # chat の回答と根拠 (部品傾向カードで検査したもの)


WITHHELD_MESSAGE = "関連するカードの原文を下に表示します。"  # 根拠を確認できない回答の代わりに出す文 (回答の文章は出さない)
EXPERT_ID_RE = re.compile(r"EXP-[A-Z0-9]+(?:-[A-Z0-9]+)*")  # 経験カードの ID (EXP-01 など)
PART_ID_RE = re.compile(r"PART-[A-Z0-9]+")  # 設計タブの質問が根拠にできるのは部品傾向カードだけ


@dataclass
class KnowledgeAnswer:
    """熟練者ナレッジの回答。cited は検索で取り出したカードのうち回答が触れたもの。

    evidence は根拠カードの原文 ({id, document, text})。回答を表示しないとき (grounded=False) は
    検索で取り出したカードの原文が入る。
    """

    message: str                                      # 回答の文章 (表示しないときは WITHHELD_MESSAGE)
    found: bool = True                                # 該当するカードがあったか
    cited: list[str] = field(default_factory=list)    # 回答が根拠として挙げ、原文も確認できたカード ID
    unverified: list[str] = field(default_factory=list)  # 回答に出てきたが検索結果に無いカードID
    retrieved: list[str] = field(default_factory=list)  # 検索で取り出したカード ID
    conversation_id: str = ""
    grounded: bool = True                               # 根拠を確認できたか (False なら回答は表示しない)
    reasons: list[str] = field(default_factory=list)  # 回答を表示しない理由
    evidence: list[dict] = field(default_factory=list)  # 根拠カードの原文


def check_knowledge(parsed: dict, conversation_id: str = "",
                    id_re: re.Pattern = EXPERT_ID_RE) -> KnowledgeAnswer:
    """カードを根拠にした応答 (熟練者ナレッジ・設計タブの質問) を検査する。登録カードの原文で根拠を示せない回答は表示しない。

    Dify 側の定義が古い・書き換えられた場合にも、アプリで同じ制限をかける。

    ハルシネーション (LLM がもっともらしい嘘を書くこと) 対策の要。確かめることは次の3つ:
      1. 回答の文中に、根拠のカード ID (例: EXP-03) が書かれているか
      2. そのカードの原文が、応答に一緒に入っているか (= 本当に登録カードから取り出したものか)
      3. 原文の無いカード ID (LLM が作った架空の ID かもしれない) が混ざっていないか
    1つでも満たさなければ、回答の文章は捨てて「表示しない」にする。
    """
    retrieved = [str(c) for c in parsed.get("retrieved") or []]
    # action "none": 該当するカードが無かった
    if parsed.get("action") == "none":
        return KnowledgeAnswer(message=str(parsed.get("message") or ""), found=False,
                               conversation_id=conversation_id)
    # 根拠カードの原文のうち、ID と本文がそろい、ID の形が正しいものだけを残す
    evidence = [{"id": str(c["id"]), "document": str(c.get("document") or ""), "text": str(c["text"])}
                for c in parsed.get("evidence") or [] if isinstance(c, dict) and c.get("id") and c.get("text")]
    evidence = [c for c in evidence if id_re.fullmatch(c["id"])]
    cards = {c["id"] for c in evidence}  # 原文を確認できたカードの ID の集合
    message = str(parsed.get("message") or "")
    reasons = [str(r) for r in parsed.get("reasons") or []]
    if parsed.get("action") != "answer":
        # Dify 側で「根拠を確認できない」と判定された応答
        # 回答が根拠に挙げたカード (原文があるもの) は、関連するカードとして原文を見せるために残す
        cited = [c for c in dict.fromkeys(str(i).upper() for i in parsed.get("cited") or []) if c in cards]
        grounded, unverified = False, [str(c) for c in parsed.get("unverified") or []]
        reasons = reasons or ["根拠を確認できない応答"]
    else:
        # 回答の文中に出てくるカード ID を順番どおり・重複なしで集める (dict.fromkeys は重複を消す小技)
        mentioned = list(dict.fromkeys(id_re.findall(message.upper())))
        cited = [c for c in mentioned if c in cards]          # 原文がある ID
        unverified = [c for c in mentioned if c not in cards]  # 原文が無い ID
        if not evidence:
            reasons.append("根拠カードの原文が応答に無い (Dify アプリの定義が古い可能性)")
        elif not cited:
            reasons.append("回答に根拠のカードIDが無い")
        if unverified and evidence:
            reasons.append("根拠の原文が無いカードIDがある (" + ", ".join(unverified) + ")")
        grounded = not reasons  # 問題が1つも無ければ根拠あり
    if cited:
        evidence = [c for c in evidence if c["id"] in cited]  # 回答が触れたカードの原文だけを見せる
    if not grounded:
        # 回答の文章は出さず、関連するカード (回答が挙げたもの。無ければ検索で取り出したもの全部) の原文を見せる。
        # 表示しない理由 (reasons) は画面には出さず、KnowledgeAnswer に残すだけ
        message = WITHHELD_MESSAGE
    return KnowledgeAnswer(message=message, cited=cited, unverified=unverified, retrieved=retrieved,
                           conversation_id=conversation_id, grounded=grounded, reasons=reasons, evidence=evidence)


# 先に入力してほしい項目 (Dify の聞き返しと同じ並び。画面の注釈に使う)
REQUIRED_INPUTS = ["目標周波数"]
OPTIONAL_INPUTS = [f"ゲイン下限 (既定{cfg.GAIN_MIN_DB:g}dB以上)", f"イメージ下限 (既定{cfg.IMG_MIN_DB:g}dB以上)", f"許容誤差 (既定{cfg.DEFAULT_TOLERANCE_MHZ:g}MHz)", "試行回数 (既定200回)"]


def resolve_targets(
    freqs: list[float],
    center: float | None,
    bandwidth: float | None,
) -> list[float]:
    """抽出した情報から、下限・中心・上限の目標周波数を決める。"""
    # 上から順に、分かっている情報が多い場合を優先して決める。足りない分は config の既定値で補う
    if center is None and len(freqs) == 1:
        center = freqs[0]

    if center is not None and bandwidth is not None:
        return cfg.targets_from_band(center, bandwidth)
    if len(freqs) >= 2:
        return sorted(freqs)
    if center is not None:
        return cfg.targets_from_band(center, cfg.DEFAULT_BANDWIDTH_MHZ)
    if bandwidth is not None:
        return cfg.targets_from_band(cfg.DEFAULT_CENTER_MHZ, bandwidth)
    return cfg.targets_from_band(cfg.DEFAULT_CENTER_MHZ, cfg.DEFAULT_BANDWIDTH_MHZ)


def _number_or(value, default: float) -> float:
    """値が無い (None・空) ときだけ既定値にする。0 は有効な値として返す (`or` だと 0 が既定値に化ける)。"""
    try:
        return default if value is None or value == "" else float(value)
    except (TypeError, ValueError):
        return default


def _parse_answer(answer: str) -> dict:
    """Difyの回答からJSONを取り出す (```json フェンス付きにも対応)。"""
    # LLM は JSON を ```json … ``` で囲んだり、前後に説明文を付けたりすることがある。
    # 囲みがあればその中を、無ければ最初の「{」から最後の「}」までを取り出して読む
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", answer, re.DOTALL)
    blob = fenced.group(1) if fenced else answer[answer.find("{") : answer.rfind("}") + 1]
    return json.loads(blob)


class DifyClient:
    """2つの Dify アプリ (設計チャットフロー・熟練者ナレッジ) を呼ぶためのクラス。"""

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        knowledge_api_key: str | None = None,
        knowledge_api_base: str | None = None,
    ):
        # 引数を省略したら .env (環境変数) の値を使う。アプリごとに API キーが別々
        self.api_key = api_key or os.getenv("DIFY_API_KEY", "")                      # 設計チャットフロー
        self.knowledge_api_key = knowledge_api_key or os.getenv("DIFY_KNOWLEDGE_API_KEY", "")
        self.api_base = (api_base or os.getenv("DIFY_API_BASE", DEFAULT_API_BASE)).rstrip("/")
        # 熟練者ナレッジは別の Dify (ローカルLLMなど) に置けるよう、接続先を分けられる
        self.knowledge_api_base = (knowledge_api_base or os.getenv("DIFY_KNOWLEDGE_API_BASE", "")
                                   or self.api_base).rstrip("/")

    @property
    def configured(self) -> bool:
        """設計チャットフローのキーが設定されているか (中身が正しいかは check_keys() で確かめる)。"""
        return bool(self.api_key)

    @property
    def knowledge_configured(self) -> bool:
        return bool(self.knowledge_api_key)

    def check_key(self, api_key: str, env_name: str, api_base: str | None = None) -> str:
        """APIキーで Dify のアプリ情報 (GET /parameters) を取れるか確かめる。問題が無ければ空文字。"""
        api_base = api_base or self.api_base
        if not api_key:
            return f"`{env_name}` が未設定です"
        try:
            response = requests.get(f"{api_base}/parameters",
                                    headers={"Authorization": f"Bearer {api_key}"}, timeout=TIMEOUT_SEC)
        except requests.RequestException as exc:
            return f"`{env_name}`: Dify ({api_base}) に接続できません ({exc.__class__.__name__})"
        # HTTP の状態コード: 401・403 = キーが違う・権限が無い、それ以外の 4xx・5xx = Dify 側のエラー
        if response.status_code in (401, 403):
            return f"`{env_name}` が無効です (HTTP {response.status_code})"
        if not response.ok:
            return f"`{env_name}`: Dify がエラーを返しました (HTTP {response.status_code})"
        return ""

    def check_keys(self) -> dict[str, str]:
        """2つのアプリのキーを確かめ、{環境変数名: 問題} を返す (問題が無いものは空文字)。

        設計に必須なのは DIFY_API_KEY。DIFY_KNOWLEDGE_API_KEY は熟練者ナレッジタブだけが使う。
        """
        return {
            "DIFY_API_KEY": self.check_key(self.api_key, "DIFY_API_KEY"),
            "DIFY_KNOWLEDGE_API_KEY": self.check_key(self.knowledge_api_key, "DIFY_KNOWLEDGE_API_KEY",
                                                     self.knowledge_api_base),
        }

    def chat(
        self,
        message: str,
        conversation_id: str = "",
        user: str = "streamlit",
        api_key: str | None = None,
        timeout: float = TIMEOUT_SEC,
        api_base: str | None = None,
    ) -> dict:
        """Dify の Chat API (/chat-messages) に1回質問し、返事を辞書で返す。2つのアプリで共通に使う。"""
        response = requests.post(
            f"{api_base or self.api_base}/chat-messages",
            headers={"Authorization": f"Bearer {api_key or self.api_key}", "Content-Type": "application/json"},
            json={
                "inputs": {},                       # アプリの入力欄 (使っていない)
                "query": message,                   # 質問文
                "response_mode": "blocking",        # 回答が全部できてからまとめて受け取る (少しずつ受け取る streaming もある)
                "conversation_id": conversation_id,  # 空なら新しい会話を始める
                "user": user,                       # 利用者の名前 (Dify の記録用)
            },
            timeout=timeout,
        )
        response.raise_for_status()  # エラーの状態コードなら例外にする
        return response.json()

    def extract(self, message: str, conversation_id: str = "") -> Instruction | Clarification | Reply:
        """設計チャットフローに発話を渡し、応答の action で振り分ける。

        未設定・失敗時は DifyError (正規表現などでの抽出には切り替えない)。
        - optimize: Instruction (アプリは条件を表示し、確認を取ってから探索する)
        - clarify: Clarification (必須の条件が足りない。探索しない)
        - chat / knowledge: Reply (探索しない)
        action が無い応答は status で判定する。
        任意の項目 (許容誤差・試行回数) で応答に無いものは config の既定値で補う。
        """
        if not self.configured:
            raise DifyError("DIFY_API_KEY が未設定です")
        try:
            payload = self.chat(message, conversation_id)
        except requests.RequestException as exc:
            raise DifyError(f"Dify に接続できません ({exc.__class__.__name__})", str(exc)) from exc

        answer = payload.get("answer", "")
        conversation_id = payload.get("conversation_id", "")
        try:
            parsed = _parse_answer(answer)
        except (json.JSONDecodeError, ValueError) as exc:
            raise DifyError("Dify の応答から設計条件のJSONを読み取れません", answer) from exc

        # action の値で、返す型を分ける (app.py の handle_design_prompt() が型を見て処理を変える)
        action = str(parsed.get("action") or ("clarify" if parsed.get("status") == "clarify" else "optimize"))
        if action == "chat":
            # 部品の質問への回答: 部品傾向カード (PART-*) を根拠にしているかを検査してから返す
            checked = check_knowledge({**parsed, "action": parsed.get("answer_status")}, conversation_id, PART_ID_RE)
            return Reply(action=action, message=checked.message, conversation_id=conversation_id, answer=checked)
        if action == "knowledge":
            return Reply(action=action, message=str(parsed.get("message") or ""), conversation_id=conversation_id)
        if action == "clarify":
            return Clarification(
                message=str(parsed.get("message") or "設計条件が足りません。"),
                missing=list(parsed.get("missing") or []),
                known=parsed.get("known") if isinstance(parsed.get("known"), dict) else {},
                conversation_id=conversation_id,
            )
        if action != "optimize":
            raise DifyError(f"Dify の応答の action ({action}) に対応していません", answer)

        # action "optimize": 設計条件がそろった。値が無い項目は config の既定値で補う
        targets = [float(v) for v in (parsed.get("target_fpeaks") or [])]
        return Instruction(
            targets_mhz=resolve_targets(targets, parsed.get("center_mhz"), parsed.get("bandwidth_mhz")),
            n_trials=int(parsed.get("n_trials") or 200),
            tolerance_mhz=float(parsed.get("tolerance_mhz") or cfg.DEFAULT_TOLERANCE_MHZ),
            gain_min_db=_number_or(parsed.get("gain_min_db"), cfg.GAIN_MIN_DB),  # 0dB は有効な下限
            img_min_db=_number_or(parsed.get("img_min_db"), cfg.IMG_MIN_DB),
            source="dify",
            reply=parsed.get("message", ""),
            conversation_id=conversation_id,
            defaulted=[str(k) for k in parsed.get("defaulted") or []],
            updated=[str(k) for k in parsed.get("updated") or []],
            raw=parsed,
        )

    def ask_knowledge(self, question: str, conversation_id: str = "") -> KnowledgeAnswer:
        """熟練者ナレッジ (経験カードを検索する別アプリ) に質問する。失敗は DifyError。"""
        if not self.knowledge_configured:
            raise DifyError("DIFY_KNOWLEDGE_API_KEY が未設定です")
        try:
            payload = self.chat(question, conversation_id, api_key=self.knowledge_api_key,
                                timeout=KNOWLEDGE_TIMEOUT_SEC, api_base=self.knowledge_api_base)
        except requests.RequestException as exc:
            raise DifyError(f"熟練者ナレッジの Dify に接続できません ({exc.__class__.__name__})", str(exc)) from exc

        answer = payload.get("answer", "")
        try:
            parsed = _parse_answer(answer)
        except (json.JSONDecodeError, ValueError) as exc:
            raise DifyError("熟練者ナレッジの応答をJSONとして読み取れません", answer) from exc
        if not isinstance(parsed, dict):
            raise DifyError("熟練者ナレッジの応答がJSONオブジェクトではありません", answer)
        return check_knowledge(parsed, payload.get("conversation_id", ""))
