"""部品傾向カードを作り直して、Dify のナレッジへ自動登録する。

流れ:
  1. build_knowledge.py を実行して データ/特徴量の傾向/02_part_trends.md を作り直す
  2. Dify の Knowledge API で、ファイル名と同じ名前のドキュメントを探し、あれば更新、無ければ作成する

登録先は設計タブの質問 (dify/design_chatflow.yml の action: chat) が検索するナレッジ (DIFY_DATASET_ID)。
探索計画用のナレッジ (方針・帯域・相互作用・探索事例・注意のカード) は、探索計画を削除した 2026-12-04 に廃止した。
熟練者ナレッジ (経験カード) には自動では登録せず、--experience を指定したときだけ、
手で書いた経験カードを別のナレッジ (DIFY_EXPERT_DATASET_*) に登録する。
DIFY_DATASET_API_KEY と DIFY_DATASET_ID を設定したときだけ Dify へ送る。失敗しても例外は投げず、
SyncReport で返す (学習と設計は止めない)。直近の結果は models/knowledge_sync.json に残す。
ドキュメントの削除はしない。

    python コード/optimizer/knowledge_sync.py              # 再生成して登録
    python コード/optimizer/knowledge_sync.py --dry-run    # 送るファイルを表示するだけ (再生成も送信もしない)
    python コード/optimizer/knowledge_sync.py --no-build   # 今あるカードをそのまま登録
    python コード/optimizer/knowledge_sync.py --experience # 経験カードを熟練者ナレッジに登録 (--dry-run 可)

初めて読む人向けのメモ:
  - ナレッジ (Dify): 文書を登録しておくと、質問に近い部分を検索して LLM に渡してくれる仕組み。
    ここではカード (Markdown の短い文書) のファイル1つを、Dify のドキュメント1つとして登録する。
  - API: プログラムから Dify を操作する窓口。requests ライブラリで HTTP の要求 (GET = 読む、POST = 書く) を送る。
  - API キー: Dify に「この操作をしてよい人です」と示す合言葉。.env に書いておき、os.getenv() で読む。
  - ナレッジは2つ (ID もキーも .env で別々に指定する):
      部品傾向 (DIFY_DATASET_ID)               … 部品傾向カード (02) を登録。設計タブの質問が検索する
      熟練者ナレッジ (DIFY_EXPERT_DATASET_ID)  … 手で書いた経験カードを登録 (--experience のときだけ)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

import config as cfg
from dify_client import DEFAULT_API_BASE, TIMEOUT_SEC

CARD_DIR = cfg.DATA_DIR / "特徴量の傾向"  # カード (md) の置き場所
BUILD_SCRIPT = cfg.PKG_DIR.parent / "knowledge" / "build_knowledge.py"  # カードを作るスクリプト
CARD_FILE = "02_part_trends.md"  # 登録するカード (部品傾向)。設計タブの質問はこれだけを検索する
EXPERT_CARD_FILE = cfg.DATA_DIR / "経験カード" / "expert_cards.md"  # 手で書くカード。熟練者ナレッジに登録する
UPDATE_WAIT_SEC = 120  # 更新が「利用不可」のとき、索引化の完了を待つ最長の秒数
REPORT_FILE = cfg.MODEL_DIR / "knowledge_sync.json"  # 直近の登録結果 (画面の「最終登録」やエラー表示に使う)
BUILD_TIMEOUT_SEC = 600  # カードの生成を待つ上限 (秒)

# 1カード = 1チャンクになる分割設定 (3_Dify構成.md §1.3)
# チャンク = Dify が検索するときの単位。カードの区切り「---」で切ることで、検索で1枚ずつ取り出せるようにする。
# 空白や URL を消す前処理は切る (カードの書式や出典を崩さないため)
PROCESS_RULE = {
    "mode": "custom",
    "rules": {
        "pre_processing_rules": [
            {"id": "remove_extra_spaces", "enabled": False},
            {"id": "remove_urls_emails", "enabled": False},
        ],
        "segmentation": {"separator": "\n---\n", "max_tokens": 2000, "chunk_overlap": 0},
    },
}


@dataclass
class SyncReport:
    """登録の結果。例外を投げる代わりにこれを返すので、呼び出し側 (アプリ) は止まらない。"""
    status: str  # ok / error / skipped (未設定) / dry-run
    message: str
    created: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # field(default_factory=…): 作るたびに新しい値を入れる (リストを共有しない・作った時刻を入れる)
    at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


class DatasetClient:
    """Dify の Knowledge API のうち、テキストのドキュメントの一覧・作成・更新だけを扱う。"""

    def __init__(self, api_key: str | None = None, dataset_id: str | None = None, api_base: str | None = None):
        # 引数を省略したら .env (環境変数) の値を使う
        self.api_key = api_key or os.getenv("DIFY_DATASET_API_KEY", "")
        self.dataset_id = dataset_id or os.getenv("DIFY_DATASET_ID", "")
        self.api_base = (api_base or os.getenv("DIFY_API_BASE", "") or DEFAULT_API_BASE).rstrip("/")

    @property
    def configured(self) -> bool:
        """キーとナレッジの ID の両方があるか (どちらか空なら登録しない)。"""
        return bool(self.api_key and self.dataset_id)

    def missing(self) -> list[str]:
        """設定されていない環境変数の名前 (画面の案内に出す)。"""
        values = {"DIFY_DATASET_API_KEY": self.api_key, "DIFY_DATASET_ID": self.dataset_id}
        return [name for name, value in values.items() if not value]

    def _request(self, method: str, path: str, **kwargs) -> dict:
        """Dify の Knowledge API に要求を送り、返事 (JSON) を辞書で返す。失敗 (4xx・5xx) は例外にする。"""
        # Authorization ヘッダーに「Bearer キー」を付けるのが Dify の API の決まり
        response = requests.request(
            method, f"{self.api_base}/datasets/{self.dataset_id}{path}",
            headers={"Authorization": f"Bearer {self.api_key}"}, timeout=TIMEOUT_SEC, **kwargs)
        if not response.ok:
            raise requests.HTTPError(f"HTTP {response.status_code}: {response.text[:200]}", response=response)
        return response.json()

    def documents(self) -> dict[str, str]:
        """ナレッジ内のドキュメント名 → ID (同じ名前が複数あれば先に返ったもの)。"""
        found: dict[str, str] = {}
        page = 1
        # 一覧は1回に100件までしか返らないので、has_more (まだ続きがある) の間はページを進めて読む
        while True:
            body = self._request("GET", "/documents", params={"page": page, "limit": 100})
            for document in body["data"]:
                found.setdefault(document["name"], document["id"])
            if not body.get("has_more"):
                return found
            page += 1

    def create(self, name: str, text: str) -> None:
        """テキストから新しいドキュメントを作る (high_quality = 埋め込みモデルでベクトル化して検索する方式)。"""
        self._request("POST", "/document/create-by-text", json={
            "name": name, "text": text, "indexing_technique": "high_quality",
            "doc_language": "Japanese", "process_rule": PROCESS_RULE})

    def update(self, document_id: str, name: str, text: str) -> None:
        """既にあるドキュメントの中身を差し替える。"""
        # 直前の登録の索引化が終わるまで、Dify は更新を受け付けない ("Document is not available")。
        # 数秒おきに再試行して、索引化の完了を待つ (最大 UPDATE_WAIT_SEC 秒)
        deadline = time.monotonic() + UPDATE_WAIT_SEC
        while True:
            try:
                self._request("POST", f"/documents/{document_id}/update-by-text", json={
                    "name": name, "text": text, "doc_language": "Japanese", "process_rule": PROCESS_RULE})
                return
            except requests.HTTPError as exc:
                if "not available" not in str(exc) or time.monotonic() >= deadline:
                    if "not available" in str(exc):
                        raise requests.HTTPError(
                            f"{exc} (Dify 側で索引化が終わっていないか、ドキュメントが無効・アーカイブです。"
                            "Dify の画面で「利用可能」になっているか確認してください)", response=exc.response) from exc
                    raise
                time.sleep(5)


def build_cards() -> None:
    """build_knowledge.py を別プロセスで実行してカードを作り直す。失敗は RuntimeError。"""
    # sys.executable = 今動いている Python。同じ Python で「python build_knowledge.py」を実行する
    done = subprocess.run([sys.executable, str(BUILD_SCRIPT)], capture_output=True, text=True,
                          timeout=BUILD_TIMEOUT_SEC)
    if done.returncode != 0:  # 0 以外 = 失敗。エラー出力の最後の500文字を理由にする
        raise RuntimeError(done.stderr.strip()[-500:] or f"終了コード {done.returncode}")


def sync(build: bool = True, dry_run: bool = False, client: DatasetClient | None = None) -> SyncReport:
    """部品傾向カードを作り直して登録する。未設定なら何もしない (カードも作り直さない)。"""
    client = client or DatasetClient()
    path = CARD_DIR / CARD_FILE

    # 確認だけ (--dry-run): ファイルの大きさを返して終わる
    if dry_run:
        size = f"{path.stat().st_size:,} bytes" if path.exists() else "未生成"
        return SyncReport("dry-run", f"送信先 {client.api_base} へ登録する対象: {CARD_FILE} ({size})")
    if not client.configured:
        return SyncReport("skipped", f"ナレッジの自動登録は未設定です ({', '.join(client.missing())})")

    report = _register(client, path, build)
    # 結果をファイルに残す (アプリの画面が次に開いたときに読む)
    try:
        REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
        REPORT_FILE.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        report.warnings.append(f"結果を保存できません: {exc}")
    return report


def _register(client: DatasetClient, path: Path, build: bool) -> SyncReport:
    """カードを作り直し (build=True のとき)、Dify に同じ名前のドキュメントがあれば更新、無ければ作成する。"""
    # 手順1: カードを作り直す
    if build:
        try:
            build_cards()
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            return SyncReport("error", "カードの生成に失敗したので、登録していません", errors=[str(exc)])
    if not path.exists():
        return SyncReport("error", "カードが無いので、登録していません", errors=[f"未生成: {path.name}"])

    # 手順2: Dify に今あるドキュメントを読み、同じ名前があれば更新、無ければ作成する
    try:
        text = path.read_text(encoding="utf-8")
        existing = client.documents().get(path.name)
        if existing:
            client.update(existing, path.name, text)
        else:
            client.create(path.name, text)
    except (OSError, requests.RequestException, ValueError, KeyError, TypeError) as exc:
        return SyncReport("error", f"Dify ({client.api_base}) のナレッジに登録できません", errors=[str(exc)])
    return SyncReport("ok", f"部品傾向カードを{'更新' if existing else '作成'}しました (索引化は Dify 側で続きます)",
                      created=[] if existing else [path.name], updated=[path.name] if existing else [])


def expert_client() -> DatasetClient:
    """熟練者ナレッジ (経験カード) の登録先。傾向カードとは別のナレッジで、接続先も分けられる。"""
    base = os.getenv("DIFY_KNOWLEDGE_API_BASE", "") or os.getenv("DIFY_API_BASE", "") or DEFAULT_API_BASE
    client = DatasetClient(api_base=base)
    # 傾向カード用の設定が混ざらないよう、専用の環境変数だけを使う
    client.api_key = os.getenv("DIFY_EXPERT_DATASET_API_KEY", "")
    client.dataset_id = os.getenv("DIFY_EXPERT_DATASET_ID", "")
    return client


def sync_experience(dry_run: bool = False, client: DatasetClient | None = None,
                    card_file: Path | None = None) -> SyncReport:
    """手で書いた経験カードを熟練者ナレッジに登録する (自動では実行しない)。"""
    client = client or expert_client()
    card_file = card_file or EXPERT_CARD_FILE
    try:
        text = card_file.read_text(encoding="utf-8")
    except OSError as exc:
        return SyncReport("error", "経験カードを読めません", errors=[str(exc)])
    start = text.find("## [EXP-")
    if start < 0:
        return SyncReport("error", "経験カード (## [EXP-…]) がありません")
    text = text[start:]  # 先頭の説明文はカードではないので送らない
    count = text.count("## [EXP-")
    if dry_run:
        return SyncReport("dry-run", f"送信先 {client.api_base} へ登録する対象: {card_file.name} ({count}枚)")
    if not (client.api_key and client.dataset_id):
        return SyncReport("skipped", "経験カードの登録先が未設定です "
                                     "(DIFY_EXPERT_DATASET_API_KEY, DIFY_EXPERT_DATASET_ID)")
    try:
        remote = client.documents()
        existing = remote.get(card_file.name)
        if existing:
            client.update(existing, card_file.name, text)
        else:
            client.create(card_file.name, text)
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        return SyncReport("error", "経験カードを登録できません", errors=[str(exc)])
    return SyncReport("ok", f"経験カード{count}枚を{'更新' if existing else '作成'}しました (索引化は Dify 側で続きます)",
                      created=[] if existing else [card_file.name], updated=[card_file.name] if existing else [])


def last_report() -> SyncReport | None:
    """直近の登録結果をファイルから読む。まだ無い・読めないときは None。"""
    try:
        return SyncReport(**json.loads(REPORT_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None


def format_report(report: SyncReport) -> str:
    """登録結果を、コマンドの画面に出す文字列にする。"""
    lines = [f"[{report.status}] {report.message}"]
    lines += [f"  エラー: {e}" for e in report.errors]
    lines += [f"  注意: {w}" for w in report.warnings]
    return "\n".join(lines)


def main() -> None:
    """コマンドとして実行したときの入口。オプションを読んで登録し、失敗なら終了コード 1 で終わる。"""
    # argparse: 「--dry-run」のようなオプションを読み取る標準ライブラリ
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="送るファイルを表示するだけ")
    parser.add_argument("--no-build", action="store_true", help="カードを作り直さずに登録する")
    parser.add_argument("--experience", action="store_true",
                        help="経験カード (データ/経験カード/expert_cards.md) を熟練者ナレッジに登録する")
    args = parser.parse_args()

    load_dotenv(cfg.ROOT_DIR / ".env")
    if args.experience:
        report = sync_experience(dry_run=args.dry_run)
        print(format_report(report))
        sys.exit(1 if report.status == "error" else 0)
    report = sync(build=not args.no_build, dry_run=args.dry_run)
    print(format_report(report))
    sys.exit(1 if report.status == "error" else 0)


if __name__ == "__main__":
    main()
