# OpenETA

<p align="center">
  <img src="docs/assets/openeta-header-libero-merged.png" alt="OpenETA — Embodied Task Agent" width="100%">
</p>

[English](README.md) · [简体中文](README.zh-CN.md) · **日本語**

[📄 論文 (η₀)](https://arxiv.org/abs/2612.40976) ·
[📄 論文 (ETA)](https://arxiv.org/abs/2608.03924) ·
[🌐 プロジェクトページ](https://openmoss.ai/OpenETA/) ·
[🤗 モデル重み (HuggingFace)](https://huggingface.co/collections/OpenMOSS-Team/openeta) ·
[💻 GitHub](https://github.com/OpenMOSS/OpenETA)

[![Papers with Code: LIBERO-Pro](https://paperswithcode.co/api/v1/papers/136694/leaderboard-badge.svg?eval=53288&live=1)](https://paperswithcode.co/api/v1/papers/136694/leaderboard-badge-link?eval=53288)

> **知能をデジタル世界から物理世界へと拡張する、新しいエージェントパラダイム。**

物理的知能の本質は、現実世界と閉じた因果ループを形成することにあります。すなわち現在の状態を理解し、行動によって世界を変化させ、その実際の結果を観察して信念を更新し、継続的な相互作用を通じて経験を蓄積することです。最先端のエージェントモデルはすでにデジタル領域でこの能力を発揮し始めていますが、そのループを物理世界へ確実に拡張する基盤が依然として不足しています。

OpenETA は、デジタルエージェント（Digital Agent）から物理エージェント（Physical Agent）への移行を新たなパラダイムとして探求します。身体性知能を単なる「観測から行動への写像」に還元するのではなく、エージェントを世界の因果連鎖の内部に配置することで、知覚・行動・検証・学習をひとつの連続したプロセスとして統合します。

このパラダイムに基づき、現在の `main` ブランチではオープンウェイトの具身モデル **ETA0-27B** を中心とした軽量ワークベンチ＆推論基盤 **ETA0 System** を提供します。ETA0-27B はユーザーの最終目標を受け取り、1 ラウンド内で自律的に観察・計画・ネイティブ進捗確認（`check_task_completion`）・連続アクション実行を行います。任意の上位マルチモーダルモデルはラウンド境界でのみ介入し、必要な確認質問、指示のグラウンディング、成功例や読み取り専用スキルカードの選択、および予算到達後の引き継ぎ改訂を担います。旧 Stage 2 マルチツール基盤は [`release/2026-09-06-stage2-mcp-harness`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-09-06-stage2-mcp-harness) ブランチに保存されています。

[27B モデル配備ガイド（vLLM / DFlash2）](docs/serving.md) · [リクエスト単位実行と対照評価](docs/request-harness.md) · [進捗クエリ対照アブレーション](docs/progress-query-ablation.md) · [旧版ラウンド内監督方式](docs/executor-led.md) · [ベースハーネス仕様](docs/base-harness.md)

## 最新情報（What's New）

- **2026-12-25** — **[OpenETA-RL](https://github.com/OpenMOSS/OpenETA-RL)：** 独立した具身エージェント向け RLVR 学習・標準化評価・実機制御フレームワークを公開しました。**Default-Transparent / Denylist-Only** ワークスペース、**Clean MCP** 制御インタフェース、カーネルレベル Landlock + UID 隔離、および 5 つのオープンソース Coding Harness（`pi` / `codex` / `kimi_code` / `opencode` / `deepseek_harness`）を備え、計算基盤非依存の RLVR コア（PEAR Top-K Score Centering、トークン単位 TIS、mean-only GRPO、`episode_token_mean`、Signed Rebalance）、マルチベンチマーク環境（LIBERO / LIBERO-Pro / RoboSuite / RoboCasa / RoboTwin 2.0 / VLABench）、1 kHz Franka FR3 実機ランタイムを提供します。

- **2026-12-08** — **デュアルシステム v2 ＆ `eta0/` パッケージ整理（`main`）：** コア実行系を `eta0/` パッケージ、補助ツールを `scripts/` に整理し、デュアルシステム v2 ハーネス（`research/`）を統合しました。選択的ファストパス・ルーティング、語用的明確化とグラウンディング、停滞トリガー型視覚診断ハンドオフ、4 ブロック接頭辞安定ステージ圧縮、1.5 秒 MuJoCo 物理リリース監査、および公開済み重み [`OpenMOSS-Team/ETA0-preview-27B-1204`](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-1204) 向けネイティブ XML アクション整合を備えています。

- **2026-11-30** — **ETA0-27B & ETA0 System（新 `main`）：** **ETA0-27B** 本体および **DFlash2** 投機的デコーディング用ドラフト重み（**RTX 5090 単GPU での高速ローカル起動に対応**）を公開するとともに、軽量なリクエスト境界ワークベンチをリリースしました。汎用起動スクリプト `deploy/serve_vllm.py`（標準 vLLM / DFlash2）、適応型コンテキスト圧縮、ライブ 2 視点映像・安全停止ボタンを備えたブラウザ **GUI Gate**、宣言的タスクプロファイル＆SHA-256 検証済み読み取り専用スキルカード、およびハードウェア非依存のワンプロンプト配備を提供します。旧 Stage 2 マルチツール基盤は [`release/2026-09-06-stage2-mcp-harness`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-09-06-stage2-mcp-harness) ブランチへアーカイブしました。

- **2026-10-16** — **RoboDojo + 人間協調型 Harness RSI：**
  [`release/2026-10-16-robodojo-v112-rsi`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-10-16-robodojo-v112-rsi) ブランチで RoboDojo 向け Codex CLI ハーネスを追加。42 タスク・**GPT-6 Astra / high** での暫定累積カバレッジは **54.8% Pass@1 → 64.3% RSI Pass@2 → 66.7% RSI Pass@3** を達成しました（バージョン横断・人間補助付きの中間値）。
  [セットアップ](https://github.com/OpenMOSS/OpenETA/blob/release/2026-10-16-robodojo-v112-rsi/docs/robodojo-v112.md) ·
  [評価プロトコルと詳細結果](https://github.com/OpenMOSS/OpenETA/blob/release/2026-09-06-stage2-mcp-harness/docs/robodojo-rsi-results.md)

  ![RoboDojo interim RSI cumulative success coverage](docs/assets/robodojo-rsi-progress-20261016.png)

- **2026-09-06** — **Stage 2 Agent Harness：** 35 の検証済みツール契約・永続ロールアウト付き有界コンテキスト・Human VLM コンソールを備えた Stage 2 閉ループ基盤を公開（現在は [`release/2026-09-06-stage2-mcp-harness`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-09-06-stage2-mcp-harness) に保存）。

- **2026-08-03** — **OpenETA for Codex：** [`release/2026-08-03-codex-libero`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-08-03-codex-libero) ブランチを公開。`gpt-5.6-sol`（medium reasoning effort）により全 130 LIBERO タスクで **70.8% Pass@1**・**90.0% Pass@5** を達成。

- **2026-07-27** — **実機配備：** 実機配備スタック・ハードウェアインタフェースを含む [`release/2026-07-27-real-robot-stack`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-07-27-real-robot-stack) ブランチを公開。

- **2026-07-25** — **Physical Hello World：** エージェントループを物理世界へ拡張する OpenETA 初回公開。

## 主要な評価結果（[テクニカルレポート arXiv:2612.40976](https://arxiv.org/abs/2612.40976)）

### シミュレーションベンチマーク（計 1,640 試行）

| モデル | LIBERO (400) | LIBERO-Pro (1,000) | RoboCasa Cosmos (240) | LIBERO-10 (100) | LIBERO-Pro-10 (250) |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B Base | 18.0% | 17.2% | 25.0% | 10.0% | 9.6% |
| Kimi K3.1 Pro（教師モデル†） | 64.0% | 62.3% | 28.5% | 45.0% | 39.6% |
| PEAR（27B RL） | 72.0% | 61.5% | 33.8% | 47.0% | 34.8% |
| Stage 1（392 万件の身体性事前学習） | 68.3% | 64.3% | 35.0% | 42.0% | 39.2% |
| Stage 2 only（LIBERO 2,083 軌跡のみ） | 85.5% | 79.9% | 50.4% | 63.0% | 51.2% |
| **η₀ / ETA0-27B（フル S1+S2）** | **88.5%** | **82.0%** | **53.3%** | **69.0%** | **51.6%** |

- **摂動ロバスト性（LIBERO-Pro）：** η₀ は全体で **82.0%**（VLA の 44.0%–53.0%、WAM の 45.6%–51.4% を大幅に上回る）を達成し、タスク変更で **81.0%**（VLA は 0.0%–0.8%）、位置変化で **82.0%**（VLA は 0.0%–20.8%）を記録しました。1 試行 10 分以内で **668 / 1,000**（66.8%）を完遂しています（成功 820 試行の平均 7.48 分・中央値 4.02 分）。
- **ゼロショット実機転移＆ワンショットスキル転移：** 実機追加学習なしで Franka 単腕 **29 / 30** 試行を完遂（ブロック **10/10**、食材 **10/10**（Qwen Base は 1/20）、ルール仕分け **4/5**、移動中ブロック変位からの回復 **5/5**（Stage 2 only も 5/5））。学習時に未見の **Piper 双腕** へゼロショット転移して長尺調理タスクを完遂し、数字 `2` の 1 回のデモからホワイトボードに **ETA** を書くワンショットスキル転移も確認されました。

## モデル重みと推論配備（[HuggingFace コレクション](https://huggingface.co/collections/OpenMOSS-Team/openeta)）

| アーティファクト | 種別・精度 | 用途・概要 | HuggingFace リポジトリ |
|---|---|---|---|
| **ETA0-27B** | モデル · BF16 (27.8B) | **正式リリース版**（Stage 1 + Stage 2 JSON Step 2279、Qwen3.8-27B ベース、`arXiv:2612.40976` 主評価重み） | [OpenMOSS-Team/ETA0-27B](https://huggingface.co/OpenMOSS-Team/ETA0-27B) |
| **ETA0-preview-27B-1204** | モデル · BF16 (27.4B) | XML ツール呼び出し追加学習プレビュー版（step6000 から +1,575 ステップ、デュアルシステム v2 `xml_action` 整合） | [OpenMOSS-Team/ETA0-preview-27B-1204](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-1204) |
| **ETA0-preview-27B-1204-NVFP4** | モデル · NVFP4 / FP8 (~22.9 GB) | `1204` の混合精度量子化版（NVIDIA Model Optimizer 0.48.0、**RTX 5090 単GPU ローカル配備向け**） | [OpenMOSS-Team/ETA0-preview-27B-1204-NVFP4](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-1204-NVFP4) |
| **ETA0-preview-27B-1204-DFlash2** | ドラフト · BF16 (~1.92B / 3.85 GB) | `ETA0-preview-27B-1204`（BF16）および `1204-NVFP4` 共用の DFlash2 投機的デコーディング用ドラフト | [OpenMOSS-Team/ETA0-preview-27B-1204-DFlash2](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-1204-DFlash2) |
| **ETA0-preview-27B** | モデル · BF16 (27.4B) | 初期 Stage 1 事前学習プレビュー重み（step6000） | [OpenMOSS-Team/ETA0-preview-27B](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B) |
| **ETA0-preview-27B-DFlash2** | ドラフト · BF16 (~1.92B / 3.85 GB) | `ETA0-preview-27B` 向け DFlash2 投機的デコーディング用ドラフト | [OpenMOSS-Team/ETA0-preview-27B-DFlash2](https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-DFlash2) |
| **ETA0-PostTraining-Data** | データセット · Parquet | 正式 ETA0 Stage 1 / Stage 2 事後学習レシピのシミュレーションデータ（Parquet） | [OpenMOSS-Team/ETA0-PostTraining-Data](https://huggingface.co/datasets/OpenMOSS-Team/ETA0-PostTraining-Data) |

本リポジトリには社内パス依存を排除した汎用起動スクリプト [deploy/serve_vllm.py](deploy/serve_vllm.py) が含まれており、ローカル NVIDIA GPU の枚数と VRAM を自動検出して TP・コンテキスト長を決定し、512×512 画像カナリア検証後に `client.json` を自動出力します：

```bash
# 方式 1：正式版 ETA0-27B（BF16 標準 vLLM、GPU 構成に応じ TP とコンテキスト長を自動設定）
python3 deploy/serve_vllm.py --model OpenMOSS-Team/ETA0-27B

# 方式 2：RTX 5090 単GPU ローカル高速配備（NVFP4 + DFlash2 投機的デコーディング）
python3 deploy/serve_vllm.py \
  --model OpenMOSS-Team/ETA0-preview-27B-1204-NVFP4 \
  --draft OpenMOSS-Team/ETA0-preview-27B-1204-DFlash2
```

RTX 5090 単GPU／マルチ GPU 推奨設定、量子化オプション、`--dry-run` 確認、リモート接続手順は[27B モデル配備ガイド](docs/serving.md)を参照してください。

## コーディングエージェント向けワンプロンプト配備

ターミナル実行権限を持つコーディングエージェント（Claude Code、Codex、Cursor、Antigravity など）へ以下をそのまま送信してください：

> `OpenMOSS/OpenETA` をクローンし、README に従って ETA0 System をセットアップして 1 件のリクエストを完走させてください。特定のハードウェアや推論基盤を前提にせず、まず現在の OS・GPU/VRAM・Python・オフスクリーン描画環境を確認してください。そのうえで私の実際の 27B 環境（既存の OpenAI 互換エンドポイントを再利用、`deploy/serve_vllm.py` でローカルまたはリモート GPU に標準 vLLM または DFlash2 で 27B を起動、あるいは 27B 未準備ならオフライン対話デモで先に検証）に応じて不足している必須設定だけを質問し、準備完了後に可能なら `--gate` ブラウザ引き継ぎ UI 付きで実行して、検出環境・採用した配備ルート・有効化した機能・環境検証目標・成功フラグ・レシートのパスを報告してください。

### コーディングエージェント配備ルート判断表（ハードウェア非依存）

エージェントはまず環境確認（OS、`nvidia-smi` / Apple Silicon、Python / `uv`、ネットワーク、既存エンドポイント）を行い、状況に応じて下記ルートを選択します：

| シナリオ | 対象環境と前提 | 推奨ルート |
|---|---|---|
| **A. 利用可能な 27B サービスが既にある** | ローカル・LAN・クラウドの 27B へ接続できる任意の Linux / macOS | 接続情報を `client.json` に保存し、`python3 deploy/first_run.py --gate 8765` を実行 |
| **B. 手元の GPU に 27B を配備する（vLLM / DFlash2）** | RTX 5090 単GPU、80 GB 単GPU、またはマルチ GPU NVIDIA 環境 | [deploy/serve_vllm.py](deploy/serve_vllm.py)（[配備ガイド](docs/serving.md)参照）で GPU 自動検出・起動して `client.json` を生成。実行器はサーバー側のコンテキスト長に自動追従（`/tokenize` 非対応時はローカル推定へフォールバック。厳密な `262144` 検証には `--strict-serving-profile` を指定）し、ルート A へ進む |
| **C. 27B 未準備／ノート PC で手軽に体験** | macOS / Linux / CPU のみ、またはインストールと GUI 確認を先行 | 下の「ローカル・オフライン体験」の `examples/request_demo.py --gate 8765` を実行 |

### 最初の実 LIBERO リクエスト

アクセス可能な 27B OpenAI Chat Completions エンドポイント（vLLM `/tokenize` があれば精密カウント、無ければ保守的ローカル推定に自動切替）、Git、`uv` が必要です。オフスクリーン描画要件は OS により異なります：
- **ヘッドレス Linux**：既定は Mesa（`MUJOCO_GL=osmesa`、Ubuntu では `libosmesa6`・`libgl1` が必要）。GPU 搭載環境では `MUJOCO_GL=egl` も利用可能。
- **macOS**：OS 標準のグラフィックスを使用するため Mesa 不要。

リポジトリルートから実行します（`--list-tasks` で内蔵 40 タスクを一覧表示、`--dry-run` でシミュレーションを起動せずにコマンドを事前確認可能。設定テンプレートは [examples/client.example.json](examples/client.example.json) と [examples/upper.example.json](examples/upper.example.json) を参照し、秘密ファイルは `chmod 600` を推奨）：

```bash
# 内蔵タスク一覧の確認・宣言的プロファイルのドライラン
python3 deploy/first_run.py --list-tasks --suite libero_goal
python3 deploy/first_run.py --profile configs/profiles/libero_goal_drawer.json --dry-run

# 実 LIBERO リクエストの実行
export ETA0_EXECUTOR_CLIENT=/path/to/private/client.json
python3 deploy/first_run.py --profile configs/profiles/libero_object_default.json --gate 8765
```

ランチャーはユーザーキャッシュ内に Python 3.11 環境を作成し、依存フィンガープリントでインストール済み状態をキャッシュ（2 回目以降は再インストール不要、更新時は `--reinstall`）、固定リビジョンの LIBERO アセットを取得します。既存環境を再利用する場合は `ETA0_SIM_PYTHON`・`ETA0_LIBERO_ROOT`、キャッシュ先は `ETA0_CACHE` で指定できます。既定タスクは `libero_object` task 0・初期状態 5 で、毎回新しい `outputs/first-request-*` に結果を保存します。

| プライベート設定 | 有効になる機能 |
|---|---|
| `ETA0_EXECUTOR_CLIENT` | 27B 自律実行。`base_url`、`model`、`api_key`、任意の `max_model_len`・`api_style`（`"vllm"` / `"openai"`）を含む JSON |
| `ETA0_UPPER_CONFIG`（または `ETA0_UPPER_BASE_URL`/`MODEL`/`API_KEY`）を追加 | 上位視覚モデルによる確認質問と指示グラウンディング。`allowed_returned_models` 指定可 |
| `ETA0_DEMO_LIBRARY` を追加 | 成功軌跡ライブラリ（`library.json`）からのデモ選択 |
| 任意の `--profile` / `--skills-dir` / `--skill` | 宣言的タスクプロファイルおよび SHA-256 検証済み読み取り専用 Markdown スキルカード（[skills/](skills/)、厳格な Tool/Skill 分離） |

**ビジュアル GUI Gate の起動**：`python3 deploy/first_run.py --gate 8765` を実行し、端末に表示された `#<token>` 付き完全 URL をブラウザで開きます。リモート環境の場合は先にローカル PC から `ssh -N -L 8765:127.0.0.1:8765 <SSH エイリアス>` を実行してください。5 段階ステッパー、拡大ライトボックス付き 2 視点カメラモニタ、シーンテレメトリ、確認対話履歴、指示差分バッジとワンクリック復元、デモ採用トグル、**実行中ライブ映像更新と安全停止ボタン**、コピー可能な完了レシートを備えています。`--gate` を省略するとヘッドレスで直接実行されます。

## ローカル・オフライン体験

Python 3.10 以上が必要です。スクリプトモデルと 2 ステップ模擬ロボットを使い、GPU や API キーなしで 2 ラウンド継続と GUI Gate の全フローを体験できます。

```bash
uv venv --python 3.12
uv pip install -e '.[dev]'
.venv/bin/python examples/request_demo.py --output outputs/first-request
# オプション：ブラウザ上で確認質問への回答と引き継ぎレビューを体験
.venv/bin/python examples/request_demo.py --gate 8765 --output outputs/gui-demo
.venv/bin/python -m pytest -q
```

LIBERO のタスク意味情報と受動的な完了フィードバックは `eta0.libero_bench` に同梱されており、非公開 Git へのアクセスは不要です。[由来と互換性](eta0/libero_bench/UPSTREAM.md)を参照してください。

## リポジトリブランチとエコシステム

| ブランチ / リポジトリ | 概要 |
|---|---|
| `main`（現在） | **ETA0-27B & ETA0 System（2026-11-30 / 2026-12-08）**：`eta0/` ランタイム、デュアルシステム v2（`research/`）、vLLM/DFlash2 配備、GUI Gate、LIBERO 評価、プロファイル＆読み取り専用スキルカード |
| [`release/2026-10-16-robodojo-v112-rsi`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-10-16-robodojo-v112-rsi) | **2026-10-16 Release**：RoboDojo v112 Codex CLI 評価および暫定 RSI 実験 |
| [`release/2026-09-06-stage2-mcp-harness`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-09-06-stage2-mcp-harness) | **2026-09-06 Release**：旧 Stage 2 汎用マルチツール基盤（35 MCP ツール契約、TUI、MetaWorld / ManiSkill / RoboCasa / BEHAVIOR / Genesis） |
| [`release/2026-08-03-codex-libero`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-08-03-codex-libero) | **2026-08-03 Release**：OpenETA for Codex — LIBERO 向け軽量 Codex TUI 統合 |
| [`release/2026-07-27-real-robot-stack`](https://github.com/OpenMOSS/OpenETA/tree/release/2026-07-27-real-robot-stack) | **2026-07-27 Release**：実機配備スタック＆ハードウェアインタフェース（UR5e / RealSense） |
| [`OpenMOSS/OpenETA-RL`](https://github.com/OpenMOSS/OpenETA-RL) | 独立した具身エージェント向け RLVR コア（PEAR Top-K / TIS / GRPO / Signed Rebalance）、5 種の Coding Harness とマルチ環境 Clean MCP 評価、および 1 kHz Franka FR3 実機ランタイム |
| [`OpenETA7/ETA-Harness`](https://github.com/OpenETA7/ETA-Harness) | マルチロボット＆実機 Franka/DROID 姉妹リポジトリ（`readback → preview → execute`、PiPER、Galaxea R1 Pro）。差し替え可能な `eta0/harness.py` ループを共有 |

## 詳細 CLI とマルチモード評価

27B 単体の `--mode base` や旧来の `--mode teacher` / `--mode judge` を直接実行する場合は、[deploy/serve_vllm.py](deploy/serve_vllm.py) が生成した（または手動作成した）`client.json` を指定します：

```bash
export ETA0_EXECUTOR_CLIENT=/path/to/private/client.json
python3 deploy/run_libero.py --executor-client "$ETA0_EXECUTOR_CLIENT" \
  --mode base --suite libero_10 --task 3 --initial-index 0 --output /tmp/eta0-bowl-base
```

上位マルチモーダルモデルを環境変数で指定する場合は、`ETA0_UPPER_BASE_URL`（末尾 `/v1`）、`ETA0_UPPER_MODEL`、`ETA0_UPPER_API_KEY` を設定します（または [examples/upper.example.json](examples/upper.example.json) 形式の JSON ファイルを使用）。上位 API の一時障害（タイムアウト・切断・HTTP 408/429/5xx）は同一フレーム上で最大 4 回リトライし、その間ロボットは静止します：

```bash
python3 deploy/run_libero.py --executor-client "$ETA0_EXECUTOR_CLIENT" \
  --mode teacher --suite libero_10 --task 3 --initial-index 0 --output /tmp/eta0-bowl-teacher
```

`--planner` / `--supervisor` / `--teacher`（および `--no-*`）の組み合わせや `--instruction`、`--recover-length`、LIBERO-40 対照評価の詳細は[接続ガイド](docs/executor-led.md)、[LIBERO-40 評価ガイド](docs/libero40.md)、[11 月 24 日設計提案](docs/attempt-design-2026-11-24.md)を参照してください。他のベンチマークも `harness.run(benchmark, policy, ...)` から直接統合できます。

## 謝辞

OpenETA の初期シミュレータ統合は [RLinf](https://github.com/RLinf/RLinf) から移植・適応されました。本プロジェクトは LIBERO、MuJoCo、robosuite、MetaWorld、ManiSkill、RoboCasa、BEHAVIOR、vLLM、DFlash2、OpenETA-Benchmark などのオープンソース基盤、ならびに SAM 3、UniDepth、AnyGrasp、AnyPlace、Contact-GraspNet、GraspGenX、Molmo の成果に支えられています。

## コミュニティ

<p align="center">
  <img src="https://raw.githubusercontent.com/SII-ZhangYiFei/group-qr/main/group.png" alt="OpenETA WeChat community" width="240">
</p>

OpenETA WeChat 技術コミュニティへは上記 QR コードからご参加いただけます。

## 引用とライセンス

研究で OpenETA をご利用の際は以下をご引用ください：

```bibtex
@misc{zhang2026eta0emergencerobotuse,
      title={$\eta_0$: On the Emergence of Robot Use Capabilities in Agentic Models},
      author={Yifei Zhang and Zezheng Huai and Jinhao Wu and Yitong Chen and Yubang Wang and Yang Wang and Changyi Li and Yuhao Xu and Haocheng Xu and Jiahao Lu and Shicheng Fang and Sixian Li and Haozhe Zhang and Xuyang Ge and Lei Xiao and Pengfang Qian and Qiming Fan and Yikang Zhou and Jingjing Gong and Yang Gao and Jing Huo and Jie Tang and Hechang Chen and Yuxin Wang and Kai Lv and Xipeng Qiu},
      year={2026},
      eprint={2612.40976},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.40976}
}

@misc{chen2026etanewagenticparadigm,
      title={ETA: A New Agentic Paradigm for Embodied Tasks},
      author={Yitong Chen and Zezheng Huai and Sixian Li and Yubang Wang and Haozhe Zhang and Yifei Zhang and Hechang Chen and Jingjing Gong and Yu-Gang Jiang and Xipeng Qiu},
      year={2026},
      eprint={2608.03924},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2608.03924}
}
```

OpenETA は [Apache License 2.0](LICENSE) の下で公開されています。サードパーティ製コンポーネントおよび移植コードにはそれぞれのライセンスと著作権表示が適用されます。
