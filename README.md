# 【回路設計×AI】自動設計補助チャット

Qiita のシリーズ「【回路設計×AI】」(回路設計×AI Advent Calendar 2026) で紹介しているプロトタイプのコード・データ・Dify のチャットフローです。

ADS (Keysight Advanced Design System) の回路シミュレーション結果を学習し、チャットで伝えた条件から部品定数を探索する Streamlit アプリ「自動設計補助チャット」です。対象回路は、バリキャップダイオード (可変容量ダイオード) でチューニングするアナログ RLC バンドパスフィルタ (BPF) です。

## ドキュメント

| ファイル | 内容 |
|---|---|
| [1_プロジェクト概要.md](コード/1_プロジェクト概要.md) | アプリの全体像と仕組み。データ、サロゲートモデル、部品の選定、探索範囲の決め方、最適化、設計方針 |
| [2_Python構成.md](コード/2_Python構成.md) | 画面の使い方、Python のファイルごとの役割と処理の流れ |
| [3_Dify構成.md](コード/3_Dify構成.md) | Dify のチャットフローとナレッジの仕様、熟練者ナレッジのセットアップ手順、経験カードの書き方 |

## セットアップ手順

> **最初に: Claude と GPT の API を有料契約し、API キーを発行しておくこと**
>
> - Claude (Anthropic): <https://platform.claude.com/> で支払い方法を登録し、API キー (`sk-ant-…`) を発行する。会話の LLM に使う
> - GPT (OpenAI): <https://platform.openai.com/> で支払い方法を登録し、API キー (`sk-…`) を発行する。埋め込みモデルに使う
> - API の契約は、Claude Pro や ChatGPT Plus などの月額プランとは別。月額プランだけでは API キーを使えない

Dify の準備から `streamlit run` でアプリを起動するまでの**手順だけ**をまとめたもの。仕組みは [1_プロジェクト概要.md](コード/1_プロジェクト概要.md)、Dify の設定の補足 (チャットフローの更新など) は [3_Dify構成.md](コード/3_Dify構成.md) §1.3、画面の使い方は [2_Python構成.md](コード/2_Python構成.md) §2。

- コマンドは**リポジトリのルート (この README.md がある場所)** で実行する
- 前提: Python 3.10 以上、Docker (ローカルの Dify を使う場合)、上の2つの API キー。ADS のライセンスは不要 (シミュレーション結果の CSV を同梱)
- Dify は必須。先に Dify の準備・API キーの取得・`.env` の設定 (手順 1〜4) を済ませてから、仮想環境の作成・モデルの学習とアプリの起動に進む
- 見出しの STEP は設定全体の通し番号。続きの STEP 8〜12 (熟練者ナレッジ) は [3_Dify構成.md](コード/3_Dify構成.md) §2.3

### 0. リポジトリを取得する

```bash
git clone <このリポジトリの URL>   # まだ取得していなければ
```

### 1. Dify を起動する (STEP 0)

Dify 自体の構築は Dify の公式ドキュメントに従う。ローカル版の例:

```bash
git clone https://github.com/langgenius/dify.git   # 作業フォルダの外に置く
cd dify/docker
cp .env.example .env
docker compose up -d
```

<http://localhost> を開き、管理者アカウントを作る。「スタジオ」「ナレッジ」が見えれば OK。

### 2. Dify の初期設定 (STEP 1〜2)

図の赤い番号の順に操作する (Dify 1.16.1 の画面)。

![図: Dify の初期設定 (モデルの API キー・埋め込みモデル・空のナレッジ・ID と API キーの控え方)](図/0_README/0_2_Difyの初期設定.svg)

1. **STEP 1**: 「連携」→「モデルプロバイダー」で Anthropic と OpenAI の API キーを登録し、「システムモデル設定」の埋め込みモデルを `text-embedding-3-small` にする
2. **STEP 2**: 空のナレッジ「BPF 部品傾向」を作り、**ナレッジ ID** と**ナレッジの API キー** (`dataset-…`) を控える

### 3. 設計チャットフローを読み込み、API キーを取得する (STEP 6)

1. スタジオ → 「DSL をインポート」→ `コード/dify/design_chatflow.yml`
2. ナレッジ検索のノードで「BPF 部品傾向」を選ぶ (中身は手順 6 で登録するので、まだ空でよい)
3. 公開し、API アクセスからアプリの API キー (`app-…`) を控える

### 4. `.env` を書く (STEP 3・7)

```bash
cd <このリポジトリ>
cp -n .env.example .env
```

手順 2・3 で控えた値を、`=` の右に値だけ書く。

```bash
DIFY_API_BASE=http://localhost/v1
DIFY_DATASET_ID=1a2b3c4d-1111-2222-3333-abcdefabcdef   # ナレッジ ID (手順 2)
DIFY_DATASET_API_KEY=dataset-xxxxxxxxxxxxxxxx          # ナレッジの API キー (手順 2)
DIFY_API_KEY=app-xxxxxxxxxxxxxxxx                      # アプリの API キー (手順 3)
```

### 5. Python の仮想環境を作る

リポジトリのルートで実行する。

```bash
python3 -m venv .venv          # .venv があれば不要
source .venv/bin/activate
pip install -r requirements.txt
```

### 6. サロゲートモデルを学習し、部品傾向カードを登録する (STEP 4〜5)

```bash
source .venv/bin/activate
python3 コード/optimizer/surrogate.py   # 数分。モデルを コード/optimizer/models/ に保存し、続けてカードを Dify に登録
```

最後に `[ok] 部品傾向カードを作成しました` が出れば登録できている。Dify の画面でナレッジが「利用可能」になるのを待ち、検索設定をハイブリッド検索にする (検索テストで `PART-L2` が出れば OK)。

- `[skipped]` や `[error]` が出たら `.env` を直し、登録だけをやり直す: `python3 コード/optimizer/knowledge_sync.py`
- 学習と登録は、アプリの「サロゲートモデルを構築」ボタンでもできる

### 7. アプリを起動する (STEP 7)

```bash
source .venv/bin/activate
streamlit run コード/optimizer/app.py
```

<http://localhost:8501> を開く。

- モデルが無ければ、一番上の「サロゲートモデルを構築」を押して数分待つ
- 設計タブで入力例: `中心485MHz、帯域幅70MHz、ゲイン5dB以上、イメージ50dB以上で設計したい` → 条件の要約で「この条件で探索」を押す
- Dify の API キーは起動時に確かめる。`DIFY_API_KEY` を確認できないと設計タブのチャット入力は無効になる
- 終了は `Ctrl` + `C`。`.env` を変えたら止めて起動し直す。仮想環境から抜けるときは `deactivate`

### 2回目以降

```bash
cd <Dify の場所>/dify/docker && docker compose up -d   # Dify が止まっていたら
cd <このリポジトリ>
source .venv/bin/activate
streamlit run コード/optimizer/app.py
```

Dify 側のやり直しは不要。部品傾向カードだけを登録し直すときは、下の「その他のコマンド」の `knowledge_sync.py`。熟練者ナレッジタブも使うときは、続けて [3_Dify構成.md](コード/3_Dify構成.md) §2.3 の STEP 8〜12。画面の使い方は [2_Python構成.md](コード/2_Python構成.md) §2。

### その他のコマンド

アプリを使うだけなら不要。必要なときに、リポジトリのルートで仮想環境に入ってから (`source .venv/bin/activate`) 実行する。

可視化アプリだけを起動する:

```bash
streamlit run コード/visualizer/app.py
```

学習やカードの登録を個別に行う:

```bash
python3 コード/optimizer/surrogate.py --no-sync           # 学習だけ (カードを登録しない)
python3 コード/knowledge/build_knowledge.py               # 部品傾向カードの生成だけ
python3 コード/optimizer/knowledge_sync.py                # 部品傾向カードを生成して登録
python3 コード/optimizer/knowledge_sync.py --no-build     # 今ある部品傾向カードを登録
python3 コード/optimizer/knowledge_sync.py --experience   # 経験カードを熟練者ナレッジに登録
python3 コード/optimizer/knowledge_sync.py --dry-run      # 送らずに対象だけ表示 (--experience と併用可)
```

画面を使わずに計算だけを確かめる (先に学習が必要。目標は既定の 450 / 485 / 520MHz):

```bash
python3 コード/optimizer/importance.py          # SHAP 寄与率の表と、選んだ部品
python3 コード/optimizer/search_range.py        # 自動で決めた探索範囲
python3 コード/optimizer/optimizer.py           # 自動で決めた範囲で探索
python3 コード/optimizer/optimizer.py --fixed   # 固定範囲で探索 (比較用)
```

## フォルダ構成

```
.
├── README.md / requirements.txt / .gitignore
├── .env.example            # Dify の API 設定のひな形 (.env にコピーして使う。.env は Git に入れない)
├── .streamlit/             # 画面のテーマ
├── コード/
│   ├── 1_プロジェクト概要.md 〜 3_Dify構成.md
│   ├── optimizer/          # 自動設計補助チャット本体 (画面・サロゲート・探索・Dify 連携)
│   ├── visualizer/         # BPF 特性の可視化アプリ
│   ├── knowledge/          # 部品傾向カードの生成スクリプト
│   └── dify/               # Dify に読み込むチャットフローの定義 (設計・熟練者ナレッジ)
├── データ/
│   ├── csv/                # ADS のシミュレーション結果 (学習データ)。出典:
│   │                       #   https://github.com/gentlech0/product
│   │                       #   https://qiita.com/gentlech (Qiita 連載「回路設計 × 機械学習」)
│   ├── 特徴量の傾向/       # 部品傾向カード (生成物)
│   └── 経験カード/         # 経験カード (動作確認用の架空の事例)
└── 図/                     # 文書に貼る図 (文書ごとのフォルダに分ける)
```

## 備考

- Claude 以外の LLM (ローカル LLM など) を使う場合は、Dify に読み込んだチャットフローのモデル設定を変更する
