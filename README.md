# CIFAR-10 画像分類デモ (ResNet-18)

Mac Studio (M3 Ultra, Metal/MPS) 上で CIFAR-10 を学習・評価・推論するための最小構成です。PyTorch + torchvision を利用し、学習済みモデルを Streamlit アプリから試せます。

## 環境構築

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

> macOS + MPS で動作確認想定。`torch.backends.mps.is_available()` が True か確認してください。NVIDIA GPU 環境では自動で CUDA を選択します。

## 作業フロー（モックアップ）

```mermaid
flowchart LR
    A[環境セットアップ\nvenv / requirements] --> B[データ取得・前処理\nCIFAR-10 + Augmentation]
    B --> C[学習\ntrain_cifar10.py\nログ出力 & ベストモデル保存]
    C --> D[評価\neval_cifar10.py\nAccuracy / CM / 誤分類可視化]
    D --> E[推論デモ\nStreamlit app/main.py\nアップロード or テストサンプル]
    E --> F[改善サイクル\nハイパラ調整・再学習]
```

## 学習（CLI）

```bash
python src/train_cifar10.py \
  --data-dir ./data \
  --epochs 20 --batch-size 128 --lr 0.1 --optimizer sgd \
  --scheduler step --step-size 30 --gamma 0.1 \
  --momentum 0.9 --label-smoothing 0.0 --warmup-epochs 0
```

- ログ: `logs/training.log`
- ベストモデル: `models/cifar10_resnet18.pth` (Val Acc 最大)
- オプションで `--no-crop` / `--no-flip` でデータ拡張を無効化できます。
- Optimizer: `sgd` / `adam` / `adamw` / `rmsprop` を選択可能。
- Scheduler: `step` / `cosine` / `exponential` / `none`、必要なら `--warmup-epochs` でウォームアップ。
- 学習履歴: `logs/runs/<run_name or timestamp>/config.json` と `metrics.csv` を自動保存。

## 評価・可視化

```bash
python src/eval_cifar10.py --data-dir ./data --model-path models/cifar10_resnet18.pth
```

- 出力: テスト精度・Classification Report
- 生成: `logs/confusion_matrix.png`, `logs/misclassified.png`

## 推論・可視化デモ (Streamlit)

```bash
streamlit run app/main.py  # デフォルトポートは .streamlit/config.toml で 8530 を指定
```

- タブ構成:
  - Upload / Sample: アップロード画像またはテストセットから Top-3 予測を表示（グラフ付き）
  - Dataset Explorer: クラス分布とサンプル画像表示
  - Evaluation Results: テスト精度・Classification Report・混同行列・誤分類例を表示
  - Training Control: ハイパーパラメータを UI から設定し学習を実行（ログをライブ表示）
  - Run History: 過去の学習履歴 (`logs/runs/`) の config と metrics をプレビュー

## ディレクトリ構成

```
project-root/
  ├─ src/               # 学習・評価用モジュール
  ├─ app/               # Streamlit アプリ (+ UI モック)
  ├─ models/            # 学習済みモデル保存先
  ├─ logs/              # ログ・可視化出力
  ├─ notebooks/         # 実験用ノートブック
  ├─ .streamlit/        # Streamlit 設定 (ポートなど)
  ├─ requirements.txt
  └─ README.md
```

## メモ

- 乱数シードはデフォルト 42 (引数 `--seed` で変更)。
- Metal/MPS では一部演算が CPU fallback する場合があります。必要に応じてバッチサイズ・学習率を調整してください。
- Streamlit は既定でポート 8530 を使用します（`.streamlit/config.toml` で変更可）。
