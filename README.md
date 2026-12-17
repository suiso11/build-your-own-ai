# build-your-own-ai

![Projects](https://img.shields.io/badge/projects-58-2F81F7)
![Tests](https://img.shields.io/badge/tests-307%20passing-2EA043)
![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)

LLM / AI の構成要素をゼロから実装した学習用ポートフォリオ。トークナイザー、Transformer、GPT-2、学習手法、推論エンジン、エージェント、RAG、評価、マルチモーダル、アプリまで 8 カテゴリ・58 プロジェクト。各プロジェクトは独立した小さな実装と unittest を持つ。

## 概要

| カテゴリ | プロジェクト数 | 内容 |
| --- | ---: | --- |
| 01-foundations | 5 | トークナイザー、Transformer、GPT-2、埋め込み、MoE |
| 02-training | 8 | RL 環境、報酬モデル、RLHF、DPO、LoRA、蒸留、合成データ、ラベリング |
| 03-inference | 8 | 量子化、KV キャッシュ、推論エンジン、バッチサーバー、投機的デコーディング、ルーター、ゲートウェイ、プロンプトキャッシュ |
| 04-agents | 11 | エージェントフレームワーク、ツール呼び出し、MCP、メモリ、オーケストレーター、コーディング/ブラウザー/コンピューター/リサーチ、トレーシング |
| 05-retrieval | 7 | ベクトル DB、RAG、セマンティック検索、AI 検索エンジン、推薦、ドキュメントパーサー、OCR |
| 06-eval-safety | 8 | 評価ハーネス、LLM-as-a-judge、ベンチマーク、ガードレール、インジェクション検出、レッドチーミング、オブザーバビリティ、コードレビュー |
| 07-multimodal | 7 | 音声認識、音声合成、音声エージェント、拡散モデル、画像生成、動画キャプション、VLM |
| 08-apps | 4 | ローカルアシスタント、オンデバイスモデル、AI アプリビルダー、オートコンプリート |
| **合計** | **58** | |

- 実装: 58 / 58、テスト: 307 件（全 58 プロジェクトで pass）
- 依存: 大半は Python 標準ライブラリのみ。PyTorch（CPU）を使うのは Transformer / GPT-2 / 埋め込みモデル / MoE / 画像生成器 / VLM の 6 プロジェクト
- 構成: カテゴリごとに連番ディレクトリ。`*.py` が本体、`test_*.py` がテスト

## 動かす

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu

# 例: BPE トークナイザーのテスト
cd 01-foundations/01-bpe-tokenizer
../../.venv/bin/python -m unittest discover -v
```

全プロジェクトのテストをまとめて実行する場合:

```bash
for d in 0*/*/; do
  (cd "$d" && ../../.venv/bin/python -m unittest discover -q) || exit 1
done
```

PyTorch 以外のプロジェクトは `python3` でも動く。

## プロジェクト一覧

### 01-foundations（5）

- [BPE トークナイザー](01-foundations/01-bpe-tokenizer) — バイト単位 BPE の学習・エンコード・デコード・保存/読込
- [Transformer](01-foundations/02-transformer) — 純 PyTorch の Transformer（attention / 位置エンコーディング / ブロック）
- [GPT-2](01-foundations/03-gpt2) — BPE と接続した小型 GPT-2 の学習とテキスト生成
- [埋め込みモデル](01-foundations/04-embedding-model) — skip-gram 学習と近傍検索
- [MoE レイヤー](01-foundations/05-moe-layer) — ルーター付き Mixture-of-Experts 層

### 02-training（8）

- [強化学習環境](02-training/01-rl-environment) — 環境・報酬・エピソードの最小 RL ループ
- [報酬モデル](02-training/02-reward-model) — 選好データからスカラー報酬を学習
- [RLHF パイプライン](02-training/03-rlhf-pipeline) — 報酬モデルを使った方策更新
- [DPO トレーナー](02-training/04-dpo-trainer) — 選好ペアによる直接最適化
- [LoRA ファインチューニング](02-training/05-lora-finetune) — 低ランクアダプタと学習
- [蒸留パイプライン](02-training/06-distillation-pipeline) — teacher から student への知識蒸留
- [合成データ生成器](02-training/07-synthetic-data-generator) — 学習用データの合成
- [データラベリングツール](02-training/08-data-labeling-tool) — サンプルのラベル付け

### 03-inference（8）

- [量子化（INT8/INT4）](03-inference/01-quantization) — 重みの INT8 / INT4 量子化
- [KV キャッシュ](03-inference/02-kv-cache) — 自己回帰生成向け KV キャッシュ
- [推論エンジン](03-inference/03-inference-engine) — トークン生成ループとサンプリング
- [バッチ処理サーバー](03-inference/04-batch-server) — 複数リクエストのバッチ処理
- [投機的デコーディング](03-inference/05-speculative-decoding) — draft モデルを使う投機的生成
- [LLM ルーター](03-inference/06-llm-router) — リクエストに応じたモデル選択
- [AI ゲートウェイ](03-inference/07-ai-gateway) — レート制限・フォールバック・コスト追跡
- [プロンプトキャッシュ](03-inference/08-prompt-cache) — プロンプトの再利用キャッシュ

### 04-agents（11）

- [エージェントフレームワーク](04-agents/01-agent-framework) — ツール・ループ・状態を持つ最小エージェント
- [ツール呼び出しレイヤー](04-agents/02-tool-calling) — ツール定義・呼び出し・結果処理
- [MCP サーバー](04-agents/03-mcp-server) — JSON-RPC 2.0 ベースの MCP サーバー
- [MCP クライアント](04-agents/04-mcp-client) — MCP サーバーへの接続と呼び出し
- [エージェントメモリ](04-agents/05-agent-memory) — 重要度・新しさで検索する記憶
- [マルチエージェントオーケストレーター](04-agents/06-multi-agent-orchestrator) — 複数エージェントのタスク分配
- [コーディングエージェント](04-agents/07-coding-agent) — ファイル編集を伴うコーディングループ
- [ブラウザーエージェント](04-agents/08-browser-agent) — ブラウザ操作を抽象化したエージェント
- [コンピューター操作エージェント](04-agents/09-computer-use-agent) — GUI 操作のアクションループ
- [ディープリサーチエージェント](04-agents/10-deep-research-agent) — 調査タスクの反復実行
- [エージェントトレーシング](04-agents/11-agent-tracing) — 実行 trace の記録

### 05-retrieval（7）

- [ベクトル DB](05-retrieval/01-vector-database) — 類似検索のベクトルストア
- [RAG パイプライン](05-retrieval/02-rag-pipeline) — 検索と生成の結合
- [セマンティック検索](05-retrieval/03-semantic-search) — 埋め込みによる検索
- [AI 検索エンジン](05-retrieval/04-ai-search-engine) — 検索結果を要約する AI 検索
- [レコメンデーションエンジン](05-retrieval/05-recommendation-engine) — 類似度による推薦
- [ドキュメントパーサー](05-retrieval/06-document-parser) — ドキュメントからテキスト抽出
- [OCR モデル](05-retrieval/07-ocr-model) — 画像から文字認識

### 06-eval-safety（8）

- [評価ハーネス](06-eval-safety/01-eval-harness) — タスク・指標・レポート
- [LLM-as-a-judge](06-eval-safety/02-llm-as-judge) — LLM による回答評価
- [ベンチマーク](06-eval-safety/03-benchmark) — ベンチマーク実行と集計
- [ガードレール](06-eval-safety/04-guardrails) — 入出力のフィルタとポリシー
- [プロンプトインジェクション検出器](06-eval-safety/05-prompt-injection-detector) — 攻撃パターンの検出
- [レッドチーミングツール](06-eval-safety/06-red-teaming-tool) — 攻撃プロンプトの生成
- [オブザーバビリティダッシュボード](06-eval-safety/07-observability-dashboard) — 呼び出しログとレイテンシ集計
- [AI コードレビュアー](06-eval-safety/08-ai-code-reviewer) — diff に対するレビュー生成

### 07-multimodal（7）

- [音声認識パイプライン](07-multimodal/01-asr-pipeline) — 音声からテキストへの処理
- [音声合成モデル](07-multimodal/02-tts-model) — テキストから音声への合成
- [音声エージェント](07-multimodal/03-voice-agent) — 音声入出力の対話ループ
- [拡散モデル](07-multimodal/04-diffusion-model) — 拡散・逆拡散の学習と生成
- [画像生成器](07-multimodal/05-image-generator) — クラス条件付き DDPM（8×8 図形）
- [動画キャプションモデル](07-multimodal/06-video-captioning) — フレーム列からのキャプション生成
- [視覚言語モデル](07-multimodal/07-vlm) — パッチエンコーダ＋質問埋め込み＋回答ヘッド

### 08-apps（4）

- [ローカル AI アシスタント](08-apps/01-local-ai-assistant) — ローカルモデルを使うオフライン対話
- [オンデバイスモデル（モバイル）](08-apps/02-on-device-mobile-model) — 軽量オンデバイス推論
- [AI アプリビルダー](08-apps/03-ai-app-builder) — 指示からのアプリ生成
- [オートコンプリート](08-apps/04-autocomplete) — 文脈からの補完

## 方針と注意

- 各プロジェクトは仕組みを理解するための小規模実装。外部 API や学習済み重みに依存せず、合成データで完結する
- 実運用向けの精度・性能・スケールは対象外
