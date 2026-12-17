# build-your-own-ai

LLM / AI の構成要素をゼロから実装したまま保存するポートフォリオ。トークナイザー、Transformer、学習手法、推論エンジン、エージェント、RAG、評価、マルチモーダル、アプリまで全 58 プロジェクト。各プロジェクトは独立した小さい実装とテストを持つ。

- 実装: 58 / 58、テスト: 307 件（全 58 プロジェクトで pass）
- ベース: 大半は Python 標準ライブラリのみ。Transformer / GPT-2 / 埋め込み / MoE / VLM / 画像生成は PyTorch（CPU）
- 構成: カテゴリごとに連番ディレクトリ、`*.py` が本体、`test_*.py` が unittest

## 動かす

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu

# 例: BPE トークナイザーのテスト
cd 01-foundations/01-bpe-tokenizer
../../.venv/bin/python -m unittest discover -v
```

PyTorch 以外のプロジェクトは `python3` でも動く。

## プロジェクト一覧

| カテゴリ | プロジェクト |
| --- | --- |
| 01-foundations | [BPE トークナイザー](01-foundations/01-bpe-tokenizer) / [Transformer](01-foundations/02-transformer) / [GPT-2](01-foundations/03-gpt2) / [埋め込みモデル](01-foundations/04-embedding-model) / [MoE レイヤー](01-foundations/05-moe-layer) |
| 02-training | [強化学習環境](02-training/01-rl-environment) / [報酬モデル](02-training/02-reward-model) / [RLHF パイプライン](02-training/03-rlhf-pipeline) / [DPO トレーナー](02-training/04-dpo-trainer) / [LoRA ファインチューニング](02-training/05-lora-finetune) / [蒸留パイプライン](02-training/06-distillation-pipeline) / [合成データ生成器](02-training/07-synthetic-data-generator) / [データラベリングツール](02-training/08-data-labeling-tool) |
| 03-inference | [量子化（INT8/INT4）](03-inference/01-quantization) / [KV キャッシュ](03-inference/02-kv-cache) / [推論エンジン](03-inference/03-inference-engine) / [バッチ処理サーバー](03-inference/04-batch-server) / [投機的デコーディング](03-inference/05-speculative-decoding) / [LLM ルーター](03-inference/06-llm-router) / [AI ゲートウェイ](03-inference/07-ai-gateway) / [プロンプトキャッシュ](03-inference/08-prompt-cache) |
| 04-agents | [エージェントフレームワーク](04-agents/01-agent-framework) / [ツール呼び出しレイヤー](04-agents/02-tool-calling) / [MCP サーバー](04-agents/03-mcp-server) / [MCP クライアント](04-agents/04-mcp-client) / [エージェントメモリ](04-agents/05-agent-memory) / [マルチエージェントオーケストレーター](04-agents/06-multi-agent-orchestrator) / [コーディングエージェント](04-agents/07-coding-agent) / [ブラウザーエージェント](04-agents/08-browser-agent) / [コンピューター操作エージェント](04-agents/09-computer-use-agent) / [ディープリサーチエージェント](04-agents/10-deep-research-agent) / [エージェントトレーシング](04-agents/11-agent-tracing) |
| 05-retrieval | [ベクトル DB](05-retrieval/01-vector-database) / [RAG パイプライン](05-retrieval/02-rag-pipeline) / [セマンティック検索](05-retrieval/03-semantic-search) / [AI 検索エンジン](05-retrieval/04-ai-search-engine) / [レコメンデーションエンジン](05-retrieval/05-recommendation-engine) / [ドキュメントパーサー](05-retrieval/06-document-parser) / [OCR モデル](05-retrieval/07-ocr-model) |
| 06-eval-safety | [評価ハーネス](06-eval-safety/01-eval-harness) / [LLM-as-a-judge](06-eval-safety/02-llm-as-judge) / [ベンチマーク](06-eval-safety/03-benchmark) / [ガードレール](06-eval-safety/04-guardrails) / [プロンプトインジェクション検出器](06-eval-safety/05-prompt-injection-detector) / [レッドチーミングツール](06-eval-safety/06-red-teaming-tool) / [オブザーバビリティダッシュボード](06-eval-safety/07-observability-dashboard) / [AI コードレビュアー](06-eval-safety/08-ai-code-reviewer) |
| 07-multimodal | [音声認識パイプライン](07-multimodal/01-asr-pipeline) / [音声合成モデル](07-multimodal/02-tts-model) / [音声エージェント](07-multimodal/03-voice-agent) / [拡散モデル](07-multimodal/04-diffusion-model) / [画像生成器](07-multimodal/05-image-generator) / [動画キャプションモデル](07-multimodal/06-video-captioning) / [視覚言語モデル](07-multimodal/07-vlm) |
| 08-apps | [ローカル AI アシスタント](08-apps/01-local-ai-assistant) / [オンデバイスモデル（モバイル）](08-apps/02-on-device-mobile-model) / [AI アプリビルダー](08-apps/03-ai-app-builder) / [オートコンプリート](08-apps/04-autocomplete) |

## 注意

各プロジェクトは仕組みを理解するための小規模実装。実運用向けの精度・性能・スケールは対象外。
