# AIアプリ開発 標準手順書（Mac + Cursor + Python）

Mac Studio (M3 Ultra) で Cursor を使い、Python + PyTorch を中心にした小規模 AI アプリを素早く作るための手順まとめです。CIFAR-10 のような公開データを想定しつつ、医用画像などへの応用時も流用できる流れにしています。

## 1. 開発環境の準備

- **前提ハード/OS**: Mac Studio M3 Ultra (512 GB) / macOS 14+
- **必須ツール**: Cursor, Homebrew, Python 3.11, Git

### 1.1 Homebrew & Python (pyenv)

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install pyenv
pyenv install 3.11.7
pyenv global 3.11.7
```

### 1.2 仮想環境

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

### 1.3 必須ライブラリ

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas matplotlib jupyter streamlit
```

### 1.4 Metal (MPS) 確認

```python
import torch
print(torch.backends.mps.is_available())  # True が望ましい
```

## 2. プロジェクト構成

```
project-root/
  ├─ src/ (train.py, eval.py, models.py, datasets.py, utils.py)
  ├─ app/ (main.py)
  ├─ models/
  ├─ logs/
  ├─ notebooks/
  ├─ requirements.txt
  ├─ README.md
  └─ .venv/
```

### Cursor の役割
- 雛形ディレクトリ/ファイル生成
- Python コード作成・リファクタ・補完
- 学習ループ最適化・パフォーマンス調査
- Streamlit/Gradio UI の自動生成補助
- README やテストコードの生成

## 3. モデル開発フロー

1. **データ準備**: CIFAR-10 など公開データ。医用画像なら DICOM 変換、正規化、Train/Val/Test 分割を先に決める。
2. **データローダ** (`datasets.py`): `torchvision.datasets`, `DataLoader`, `transforms.Compose` で augmentation 設定。
3. **モデル構築** (`models.py`): ResNet/EfficientNet/自作 CNN。`nn.Module` の forward 定義。
4. **学習ループ** (`train.py`):
   - デバイス選択優先度: mps → cuda → cpu
   - 損失: CrossEntropyLoss
   - Optimizer: SGD / Adam
   - ロギング: print / tensorboard
   - ベストモデル保存 (.pth)
5. **評価** (`eval.py`):
   - Accuracy, confusion matrix, 誤分類可視化
   - モデルロード→推論まで通す

## 4. 推論 UI

- **Streamlit** (`app/main.py`):
  - 画像アップロード or サンプル選択
  - モデル読み込み (.pth)
  - 推論してクラス/確率 (Top-3) 表示
  - 起動例: `streamlit run app/main.py`
- **Gradio (代替)**:
  - `import gradio as gr`
  - ローカルブラウザ UI。閉域網でも動かしやすい。

## 5. コード管理と品質

- Git 初期化: `git init && git add . && git commit -m "initial commit"`
- Cursor に依頼するタイミング:
  - モデル設計相談、エラー調査、リファクタ
  - テストコード生成 (`pytest` 用など)
  - README/ドキュメント自動生成

## 6. 実行手順（例）

```bash
python src/train.py --epochs 50 --batch-size 128
python src/eval.py --model-path models/cifar10.pth
streamlit run app/main.py
```

## 7. トラブルシューティング

- **MPS が使えない**: macOS/PyTorch 版を確認。PyTorch 入れ直し。`device="cpu"` にフォールバック。
- **torchvision import エラー**: PyTorch と torchvision のバージョン不一致。`pip install torchvision==<version>` で揃える。
- **Streamlit が起動しない**: 仮想環境未有効化 or ポート競合 (`lsof -i:8501` で確認)。

## 8. 推奨ワークフロー

1. 新規プロジェクト作成
2. Cursor でフォルダ/コード雛形生成
3. データローダ → モデル → 学習ループを最小構成で実装
4. 短時間の試験学習 (例: 5 エポック)
5. 評価コード追加
6. Web UI 構築 (Streamlit/Gradio)
7. Cursor で全体リファクタ
8. README/Notion にまとめる
9. 学習済みモデルを保存し、推論アプリで常用
