from __future__ import annotations

import sys
import random
from collections import Counter
from pathlib import Path
from typing import Tuple

import os
import json
import subprocess
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))

from datasets import MEAN, STD, get_transforms  # noqa: E402
from models import get_model  # noqa: E402
from utils import get_device  # noqa: E402


MODEL_PATH = ROOT / "models/cifar10_resnet18.pth"
DATA_DIR = ROOT / "data"
CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


@st.cache_resource
def load_model(model_path: Path, device: torch.device) -> torch.nn.Module:
    model = get_model("resnet18", num_classes=len(CLASS_NAMES))
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


@st.cache_resource
def get_test_dataset(data_dir: Path):
    return datasets.CIFAR10(root=data_dir, train=False, download=True, transform=get_transforms(train=False))


@st.cache_resource
def get_vis_dataset(data_dir: Path, split: str = "train"):
    is_train = split == "train"
    return datasets.CIFAR10(root=data_dir, train=is_train, download=True, transform=transforms.ToTensor())


def preprocess_image(image: Image.Image) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    return transform(image.convert("RGB")).unsqueeze(0)


def predict(image_tensor: torch.Tensor, model: torch.nn.Module, device: torch.device) -> Tuple[int, torch.Tensor]:
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        top_prob, top_cls = probs.topk(3, dim=1)
    return top_cls.cpu(), top_prob.cpu()


def denormalize(img: torch.Tensor) -> torch.Tensor:
    """Undo normalization for display (CIFAR-10 stats)."""
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    img = img * std + mean
    return torch.clamp(img, 0, 1)


def render_topk_chart(top_cls: torch.Tensor, top_prob: torch.Tensor) -> None:
    """Render top-3 probabilities as a horizontal bar chart."""
    labels = [CLASS_NAMES[int(c)] for c in top_cls[0]]
    probs = [p.item() * 100 for p in top_prob[0]]
    df = pd.DataFrame({"prob": probs}, index=labels)
    st.bar_chart(df, height=200)
    for label, prob in zip(labels, probs):
        st.write(f"{label}: {prob:.2f}%")


def compute_metrics(
    model: torch.nn.Module,
    device: torch.device,
    data_dir: Path,
    batch_size: int = 256,
    num_workers: int = 2,
) -> tuple[float, str]:
    """Run evaluation on the test split and return accuracy + classification report."""
    test_ds = get_test_dataset(data_dir)
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    preds: list[int] = []
    labels: list[int] = []
    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            pred = outputs.argmax(dim=1)
            preds.extend(pred.cpu().tolist())
            labels.extend(targets.cpu().tolist())
    correct = sum(p == t for p, t in zip(preds, labels))
    acc = correct / len(labels) if labels else 0.0
    report = classification_report(labels, preds, target_names=CLASS_NAMES, digits=3)
    return acc, report


def run_training(
    data_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    optimizer: str,
    weight_decay: float,
    num_workers: int,
    scheduler: str,
    step_size: int,
    gamma: float,
    momentum: float,
    label_smoothing: float,
    log_interval: int,
    no_crop: bool,
    no_flip: bool,
    warmup_epochs: int,
    run_name: str | None,
) -> tuple[str, str, int]:
    """Call training script as a subprocess and return stdout, stderr, and exit code."""
    cmd = [
        sys.executable,
        "src/train_cifar10.py",
        "--data-dir",
        str(data_dir),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--lr",
        str(lr),
        "--optimizer",
        optimizer,
        "--weight-decay",
        str(weight_decay),
        "--num-workers",
        str(num_workers),
        "--scheduler",
        scheduler,
        "--step-size",
        str(step_size),
        "--gamma",
        str(gamma),
        "--momentum",
        str(momentum),
        "--label-smoothing",
        str(label_smoothing),
        "--log-interval",
        str(log_interval),
        "--warmup-epochs",
        str(warmup_epochs),
    ]
    if no_crop:
        cmd.append("--no-crop")
    if no_flip:
        cmd.append("--no-flip")
    if run_name:
        cmd.extend(["--run-name", run_name])

    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    return proc.stdout, proc.stderr, proc.returncode


def stream_training(
    data_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    optimizer: str,
    weight_decay: float,
    num_workers: int,
    scheduler: str,
    step_size: int,
    gamma: float,
    momentum: float,
    label_smoothing: float,
    log_interval: int,
    no_crop: bool,
    no_flip: bool,
    warmup_epochs: int,
    run_name: str | None,
):
    """
    Run training and yield incremental stdout for live display.

    Yields:
        tuple[str, int | None]: (aggregated stdout, returncode or None while running)
    """
    cmd = [
        sys.executable,
        "src/train_cifar10.py",
        "--data-dir",
        str(data_dir),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--lr",
        str(lr),
        "--optimizer",
        optimizer,
        "--weight-decay",
        str(weight_decay),
        "--num-workers",
        str(num_workers),
        "--scheduler",
        scheduler,
        "--step-size",
        str(step_size),
        "--gamma",
        str(gamma),
        "--momentum",
        str(momentum),
        "--label-smoothing",
        str(label_smoothing),
        "--log-interval",
        str(log_interval),
        "--warmup-epochs",
        str(warmup_epochs),
    ]
    if no_crop:
        cmd.append("--no-crop")
    if no_flip:
        cmd.append("--no-flip")
    if run_name:
        cmd.extend(["--run-name", run_name])

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        env=env,
    )
    buffer: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        buffer.append(line.rstrip("\n"))
        tail = buffer[-10:]  # show last 10 lines
        yield "\n".join(tail), None
    proc.wait()
    tail = buffer[-10:]
    yield "\n".join(tail), proc.returncode


def main() -> None:
    st.title("CIFAR-10 Image Classification (ResNet-18)")
    st.write("Upload an image or sample from the CIFAR-10 test set to see predictions.")

    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH}. Please train the model first.")
        return

    device = get_device()
    model = load_model(MODEL_PATH, device)

    tab_upload, tab_sample, tab_dataset, tab_eval, tab_train, tab_runs = st.tabs(
        [
            "Upload Image",
            "Sample from Test Set",
            "Dataset Explorer",
            "Evaluation Results",
            "Training Control",
            "Run History",
        ]
    )

    with tab_upload:
        uploaded = st.file_uploader("Upload an image (will be resized to 32x32)", type=["png", "jpg", "jpeg"])
        if uploaded:
            image = Image.open(uploaded)
            st.image(image, caption="Uploaded image", use_column_width=True)
            tensor = preprocess_image(image)
            top_cls, top_prob = predict(tensor, model, device)
            st.subheader("Prediction")
            render_topk_chart(top_cls, top_prob)

    with tab_sample:
        test_dataset = get_test_dataset(DATA_DIR)
        idx = st.slider("Select sample index", min_value=0, max_value=len(test_dataset) - 1, value=0)
        image, label = test_dataset[idx]
        disp = denormalize(image).permute(1, 2, 0).numpy()
        st.image(disp, caption=f"Ground truth: {CLASS_NAMES[label]}", use_column_width=True)
        tensor = image.unsqueeze(0)
        top_cls, top_prob = predict(tensor, model, device)
        st.subheader("Prediction")
        render_topk_chart(top_cls, top_prob)

    with tab_dataset:
        split = st.selectbox("Split", ["train", "test"])
        vis_dataset = get_vis_dataset(DATA_DIR, split=split)
        st.write(f"{split.capitalize()} samples: {len(vis_dataset)} / Classes: {len(CLASS_NAMES)}")

        # クラス分布
        counts = Counter(vis_dataset.targets)  # type: ignore[attr-defined]
        count_list = [counts.get(i, 0) for i in range(len(CLASS_NAMES))]
        dist_df = pd.DataFrame({"class": CLASS_NAMES, "count": count_list}).set_index("class")
        st.subheader("Class distribution")
        st.bar_chart(dist_df)

        # ランダムサンプル表示
        k = st.slider("Number of samples to preview", min_value=4, max_value=16, value=8, step=4)
        indices = random.sample(range(len(vis_dataset)), k)
        cols = st.columns(4)
        for i, idx in enumerate(indices):
            img, label = vis_dataset[idx]
            np_img = img.permute(1, 2, 0).numpy()
            cols[i % 4].image(np_img, caption=f"{CLASS_NAMES[label]} (id: {idx})", use_column_width=True)

    with tab_eval:
        st.subheader("評価アーティファクト")
        cm_path = ROOT / "logs" / "confusion_matrix.png"
        mis_path = ROOT / "logs" / "misclassified.png"
        log_path = ROOT / "logs" / "training.log"

        if "eval_metrics" not in st.session_state:
            with st.spinner("Evaluating model on test set..."):
                acc, report = compute_metrics(model, device, DATA_DIR)
            st.session_state.eval_metrics = {"acc": acc, "report": report}

        metrics = st.session_state.eval_metrics
        st.metric("Test Accuracy", f"{metrics['acc']*100:.2f}%")
        st.text_area("Classification Report", metrics["report"], height=320)

        cols = st.columns(2)
        with cols[0]:
            st.markdown("**Confusion Matrix**")
            if cm_path.exists():
                st.image(str(cm_path), use_column_width=True)
            else:
                st.info(f"{cm_path} が見つかりません。`python src/eval_cifar10.py` を実行してください。")
        with cols[1]:
            st.markdown("**Misclassified Samples**")
            if mis_path.exists():
                st.image(str(mis_path), use_column_width=True)
            else:
                st.info(f"{mis_path} が見つかりません。`python src/eval_cifar10.py` を実行してください。")

        st.markdown("**Training Log (tail)**")
        if log_path.exists():
            lines = log_path.read_text().splitlines()
            tail = "\n".join(lines[-30:]) if lines else "(log is empty)"
            st.code(tail or "(log is empty)", language="text")
        else:
            st.info(f"{log_path} が見つかりません。学習後に確認できます。")

    with tab_train:
        st.subheader("学習ハイパーパラメータ (train_cifar10.py)")
        st.caption("※長時間処理になります。短いエポックでの動作確認を推奨します。")
        with st.form("train_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                epochs = st.number_input("epochs", min_value=1, max_value=200, value=2, step=1)
                batch_size = st.number_input("batch_size", min_value=8, max_value=512, value=128, step=8)
            with c2:
                lr = st.number_input("learning rate", min_value=1e-5, max_value=1.0, value=0.1, step=0.01, format="%.4f")
                weight_decay = st.number_input("weight_decay", min_value=0.0, max_value=1.0, value=5e-4, step=1e-4, format="%.6f")
            with c3:
                optimizer = st.selectbox("optimizer", ["sgd", "adam", "adamw", "rmsprop"], index=0)
                num_workers = st.number_input("num_workers", min_value=0, max_value=8, value=2, step=1)

            scheduler = st.selectbox("scheduler", ["step", "cosine", "exponential", "none"], index=0)
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                step_size = st.number_input("step_size / T_max", min_value=1, max_value=200, value=30, step=1)
            with col_s2:
                gamma = st.number_input("gamma (Step/Exp)", min_value=0.001, max_value=1.0, value=0.1, step=0.01, format="%.3f")
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                momentum = st.number_input("momentum (SGD/RMSprop)", min_value=0.0, max_value=0.999, value=0.9, step=0.05)
            with col_m2:
                label_smoothing = st.number_input("label_smoothing", min_value=0.0, max_value=0.3, value=0.0, step=0.01, format="%.3f")
            warmup_epochs = st.number_input("warmup_epochs", min_value=0, max_value=50, value=0, step=1)
            log_interval = st.number_input("log_interval (batches)", min_value=1, max_value=500, value=50, step=1)
            run_name = st.text_input("run_name (optional)", value="")

            no_crop = st.checkbox("Disable RandomCrop", value=False)
            no_flip = st.checkbox("Disable RandomHorizontalFlip", value=False)
            submitted = st.form_submit_button("学習を実行 (ブロッキング)")

        if submitted:
            st.warning("実行中はブラウザを閉じずにお待ちください。進捗ログを下に表示します。")
            log_box = st.empty()
            final_code = None
            for output, code in stream_training(
                data_dir=DATA_DIR,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                optimizer=optimizer,
                weight_decay=weight_decay,
                num_workers=num_workers,
                scheduler=scheduler,
                step_size=step_size,
                gamma=gamma,
                momentum=momentum,
                label_smoothing=label_smoothing,
                log_interval=log_interval,
                warmup_epochs=warmup_epochs,
                no_crop=no_crop,
                no_flip=no_flip,
                run_name=run_name or None,
            ):
                log_box.code(output or "(no output yet)", language="text")
                if code is not None:
                    final_code = code
            st.write(f"Exit code: {final_code}")
            if final_code == 0:
                st.success("学習が完了しました。評価タブで最新の結果を確認してください。")
            else:
                st.error("エラーが発生しました。上記ログを確認してください。")

    with tab_runs:
        st.subheader("Run History (logs/runs)")
        runs_root = ROOT / "logs" / "runs"
        run_dirs = sorted(runs_root.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True) if runs_root.exists() else []
        if not run_dirs:
            st.info("まだ保存された学習履歴がありません。Training Control から学習を実行してください。")
        else:
            options = {d.name: d for d in run_dirs}
            selected = st.selectbox("Select run", list(options.keys()))
            run_dir = options[selected]
            cfg_path = run_dir / "config.json"
            metrics_path = run_dir / "metrics.csv"

            cols = st.columns(2)
            with cols[0]:
                st.markdown("**Run metadata**")
                st.write(f"Path: `{run_dir}`")
                if cfg_path.exists():
                    cfg = json.loads(cfg_path.read_text())
                    st.json(cfg)
                else:
                    st.info("config.json が見つかりません。")
            with cols[1]:
                st.markdown("**Metrics preview**")
                if metrics_path.exists():
                    df = pd.read_csv(metrics_path)
                    st.dataframe(df.tail(5), use_container_width=True)
                    chart_df = df.set_index("epoch")[["train_acc", "val_acc"]]
                    st.line_chart(chart_df, height=240)
                else:
                    st.info("metrics.csv が見つかりません。")


if __name__ == "__main__":
    main()
