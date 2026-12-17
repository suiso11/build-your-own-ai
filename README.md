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

- [BPE トークナイザー](01-foundations/01-bpe-tokenizer) — バイト単位 BPE トークナイザー（標準ライブラリのみ）
- [Transformer](01-foundations/02-transformer) — Decoder-only Transformer を PyTorch で実装（`nn.Transformer` 不使用）
- [GPT-2](01-foundations/03-gpt2) — 02-transformer の Transformer に学習ループ・サンプリング生成・保存/読込を追加した最小 GPT-2（BPE と接続）
- [埋め込みモデル](01-foundations/04-embedding-model) — word2vec 風 skip-gram 埋め込みモデル（負例サンプリング、PyTorch）
- [MoE レイヤー](01-foundations/05-moe-layer) — PyTorch の Mixture-of-Experts 層（FFN 群への top-k softmax ゲーティング＋Switch 風ロードバランス補助損失）

### 02-training（8）

- [強化学習環境](02-training/01-rl-environment) — 最小 RL 環境 API（バンディット、グリッドワールド、ロールアウト収集）
- [報酬モデル](02-training/02-reward-model) — Bradley-Terry ロジスティック損失で学習する線形ペアワイズ報酬モデル
- [RLHF パイプライン](02-training/03-rlhf-pipeline) — 最小の表形式 RLHF（softmax 方策、凍結参照への KL ペナルティ付き REINFORCE）
- [DPO トレーナー](02-training/04-dpo-trainer) — Direct Preference Optimization 損失と小規模な表形式ロジットトレーナー
- [LoRA ファインチューニング](02-training/05-lora-finetune) — 純 Python の LoRA 線形アダプタと凍結ベースの小型回帰トレーナー
- [蒸留パイプライン](02-training/06-distillation-pipeline) — 小型線形 softmax student への teacher-student 蒸留（標準ライブラリのみ）
- [合成データ生成器](02-training/07-synthetic-data-generator) — シード付きテンプレートによる算数文章題生成（JSONL I/O）
- [データラベリングツール](02-training/08-data-labeling-tool) — エントロピーに基づく能動学習選択と JSONL 保存付きラベリングキュー

### 03-inference（8）

- [量子化（INT8/INT4）](03-inference/01-quantization) — 対称アフィン量子化（int8 / int4、per-tensor / per-channel スケール、int4 パッキング）
- [KV キャッシュ](03-inference/02-kv-cache) — 因果 attention 向け KV キャッシュ（層ごとの追記と増分 softmax attention）
- [推論エンジン](03-inference/03-inference-engine) — 最小自己回帰デコード（greedy / temperature / top-k / top-p、シード付き RNG）
- [バッチ処理サーバー](03-inference/04-batch-server) — 決定論的トイモデル上の継続バッチングスケジューラ（preemption・メトリクス付き）
- [投機的デコーディング](03-inference/05-speculative-decoding) — draft が候補トークンを提案し target が棄却サンプリングで検証
- [LLM ルーター](03-inference/06-llm-router) — 最安の能力十分なモデルを選択し上限を守って使用量・コストを追跡
- [AI ゲートウェイ](03-inference/07-ai-gateway) — クライアント別トークンバケット制限、プロバイダフォールバック、コスト追跡
- [プロンプトキャッシュ](03-inference/08-prompt-cache) — プレフィックスプロンプトキャッシュ（正規化ハッシュ、件数/トークン LRU 削除、TTL、統計）

### 04-agents（11）

- [エージェントフレームワーク](04-agents/01-agent-framework) — ツールレジストリと JSON アクションプロトコルを使う ReAct 風エージェントループ
- [ツール呼び出しレイヤー](04-agents/02-tool-calling) — 型付きツールパラメータの検証・変換、ディスパッチ、ツール呼び出し JSON のパース
- [MCP サーバー](04-agents/03-mcp-server) — newline-delimited JSON ストリーム上の最小 MCP JSON-RPC 2.0 サーバーコア
- [MCP クライアント](04-agents/04-mcp-client) — JSON-RPC 2.0 の id 対応を備えた最小 MCP クライアント（行トランスポート）
- [エージェントメモリ](04-agents/05-agent-memory) — 短期バッファ、JSON エピソードストア、スコア付き想起、予算内圧縮
- [マルチエージェントオーケストレーター](04-agents/06-multi-agent-orchestrator) — エージェント登録、検証済みタスク DAG、レイヤーごとの並列実行
- [コーディングエージェント](04-agents/07-coding-agent) — サンドボックス化ワークスペースツールをスクリプト化モデルアクションで操作する最小コーディングエージェント
- [ブラウザーエージェント](04-agents/08-browser-agent) — HTML DOM 解析、インメモリページ、スクリプト化アクションを使う最小ブラウザーエージェント
- [コンピューター操作エージェント](04-agents/09-computer-use-agent) — クリック可能な UI 要素を持つ仮想画面を操作するコンピューター操作エージェント
- [ディープリサーチエージェント](04-agents/10-deep-research-agent) — ローカル検索、質問計画、引用付きノート、統合を行うリサーチエージェント
- [エージェントトレーシング](04-agents/11-agent-tracing) — スパン、ネストしたコンテキストマネージャ、JSON 出力による最小エージェントトレーシング

### 05-retrieval（7）

- [ベクトル DB](05-retrieval/01-vector-database) — 純 Python ベクトル DB（コサイン / L2 検索、メタデータフィルタ、JSON 永続化、任意の IVF インデックス）
- [RAG パイプライン](05-retrieval/02-rag-pipeline) — 最小 RAG パイプライン（オーバーラップチャンク、ハッシュ化 bag-of-words 検索、プロンプト構築、引用付き回答）
- [セマンティック検索](05-retrieval/03-semantic-search) — TF-IDF 検索インデックス（小文字トークン化、AND クエリ、コサインランキング、JSON 永続化）
- [AI 検索エンジン](05-retrieval/04-ai-search-engine) — ローカル検索エンジン（インメモリのリンクグラフクロール、HTML テキスト抽出、転置インデックス、BM25、スニペット）
- [レコメンデーションエンジン](05-retrieval/05-recommendation-engine) — item-item 協調フィルタリング推薦（人気度フォールバック、precision@k）
- [ドキュメントパーサー](05-retrieval/06-document-parser) — 構造化ドキュメントパーサー（Markdown、HTML、最小 PDF テキスト抽出）
- [OCR モデル](05-retrieval/07-ocr-model) — スクラッチ OCR（5×7 ビットマップ数字フォント、合成描画、分割、テンプレートマッチング）

### 06-eval-safety（8）

- [評価ハーネス](06-eval-safety/01-eval-harness) — 小さな評価ハーネス（ケース実行、出力チェック、集計、JSON 出力）
- [LLM-as-a-judge](06-eval-safety/02-llm-as-judge) — ルーブリックプロンプト、スコア / 勝者パース、スワップ緩和ペア評価、一致統計
- [ベンチマーク](06-eval-safety/03-benchmark) — 小型で決定論的なベンチマークスイート（タスク別採点、計時、候補 / ベースライン比較）
- [ガードレール](06-eval-safety/04-guardrails) — 合成可能なガードレールパイプライン（PII・長さ・ブロックリスト・許可リストの block / redact / flag フィルタ）
- [プロンプトインジェクション検出器](06-eval-safety/05-prompt-injection-detector) — パターンベースの検出器（重み付きスコア、一致スパン、閾値判定）
- [レッドチーミングツール](06-eval-safety/06-red-teaming-tool) — シード付きツール（テンプレート攻撃、決定論的ミューテータ、ターゲットランナー、レポート）
- [オブザーバビリティダッシュボード](06-eval-safety/07-observability-dashboard) — イベント取り込み、モデル・時間バケット集計、テーブル / JSON 出力
- [AI コードレビュアー](06-eval-safety/08-ai-code-reviewer) — unified diff 向けルールベースレビュアー（パース、チェック、ランキング、Markdown レポート）

### 07-multimodal（7）

- [音声認識パイプライン](07-multimodal/01-asr-pipeline) — 合成サイン波混合発話に対する孤立単語音声認識
- [音声合成モデル](07-multimodal/02-tts-model) — 最小テキスト音声合成（書記素→音素マップ、長さモデル、加算フォルマントサイン合成、stdlib WAV 出力）
- [音声エージェント](07-multimodal/03-voice-agent) — 注入可能な ASR / LLM / TTS コンポーネントを持つ音声エージェント状態機械
- [拡散モデル](07-multimodal/04-diffusion-model) — 純 Python のスクラッチ DDPM 拡散モデル
- [画像生成器](07-multimodal/05-image-generator) — torch のクラス条件付き DDPM（8×8 単チャネル図形、"circle" vs "square"）
- [動画キャプションモデル](07-multimodal/06-video-captioning) — 合成動画キャプショニング（連結成分検出、最近傍セントロイド追跡、動きキャプション）
- [視覚言語モデル](07-multimodal/07-vlm) — 合成図形・色の VQA 向け小型学習済み torch 視覚言語モデル

### 08-apps（4）

- [ローカル AI アシスタント](08-apps/01-local-ai-assistant) — オフラインローカルアシスタント（差し替え可能なモデルバックエンド、組み込みツール、JSON セッション）
- [オンデバイスモデル（モバイル）](08-apps/02-on-device-mobile-model) — オンデバイス小型 MLP ランタイム（int8 per-tensor 量子化重み、JSON バンドル）
- [AI アプリビルダー](08-apps/03-ai-app-builder) — テキスト仕様から小さな静的 Web アプリ（`index.html` + `styles.css`）を生成
- [オートコンプリート](08-apps/04-autocomplete) — コードオートコンプリート（コンテキストバックオフ付き n-gram トークン言語モデル、JSON 永続化）

## 方針と注意

- 各プロジェクトは仕組みを理解するための小規模実装。外部 API や学習済み重みに依存せず、合成データで完結する
- 実運用向けの精度・性能・スケールは対象外
