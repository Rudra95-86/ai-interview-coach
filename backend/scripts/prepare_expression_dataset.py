"""
FER-2013 Facial Expression Recognition Dataset Preparation & CNN Training Pipeline.
Uses the complete, genuine FER-2013 dataset (28,709 train, 3,589 validation, 3,589 test),
trains a Convolutional Neural Network (SimpleCNN) with class-balanced weighting and validation
checkpoint selection, exports the model to ONNX, verifies numerical equivalence between
PyTorch and ONNX, and persists the verified artifact manifests.
"""

import copy
import hashlib
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ==================== Configuration ====================
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "external"
PARQUET_TRAIN_PATH = DATA_DIR / "fer2013_train.parquet"
PARQUET_VALID_PATH = DATA_DIR / "fer2013_valid.parquet"
PARQUET_TEST_PATH = DATA_DIR / "fer2013_test.parquet"

MODEL_DIRS = [
    BASE_DIR / "models",
    BASE_DIR / "backend" / "models",
]

HF_BASE_URL = "https://huggingface.co/datasets/AutumnQiu/fer2013/resolve/main/data"

CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


class SimpleCNN(nn.Module):
    """
    CNN Architecture for 48x48 Grayscale Facial Expression Classification.
    Input: [B, 1, 48, 48], values normalized to [0.0, 1.0].
    Output: [B, 7] logits.
    """
    def __init__(self, num_classes=7):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)  # 48x48 -> 24x24
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)  # 24x24 -> 12x12
        self.dropout1 = nn.Dropout(0.25)
        self.fc1 = nn.Linear(64 * 12 * 12, 128)
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.dropout1(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        logits = self.fc2(x)
        return logits


class FERParquetDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.labels = df["label"].values.astype(np.int64)
        images_list = []
        for item in df["image"]:
            if isinstance(item, dict) and "bytes" in item:
                pil_img = Image.open(io.BytesIO(item["bytes"])).convert("L")
                arr = np.array(pil_img, dtype=np.float32)
            elif isinstance(item, np.ndarray):
                arr = item.astype(np.float32)
            else:
                arr = np.zeros((48, 48), dtype=np.float32)
            if arr.shape != (48, 48):
                arr = np.array(Image.fromarray(arr.astype(np.uint8)).resize((48, 48)), dtype=np.float32)
            images_list.append(arr)
        # Normalize [0, 255] -> [0.0, 1.0], shape [N, 1, 48, 48]
        self.images = np.stack(images_list)[:, None, :, :] / 255.0

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.from_numpy(self.images[idx]), torch.tensor(self.labels[idx])


def download_or_load_data():
    """
    Loads complete genuine FER-2013 data: train (28,709), valid (3,589), and test (3,589).
    Downloads any missing splits directly from HuggingFace dataset repository.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    import urllib.request

    urls = {
        PARQUET_TRAIN_PATH: f"{HF_BASE_URL}/train-00000-of-00001.parquet",
        PARQUET_VALID_PATH: f"{HF_BASE_URL}/valid-00000-of-00001.parquet",
        PARQUET_TEST_PATH: f"{HF_BASE_URL}/test-00000-of-00001.parquet",
    }

    for path, url in urls.items():
        if not path.is_file() or path.stat().st_size < 1_000_000:
            print(f"Downloading {path.name} from {url}...")
            urllib.request.urlretrieve(url, path)
            print(f"Saved {path} ({path.stat().st_size} bytes)")

    if PARQUET_TRAIN_PATH.is_file() and PARQUET_VALID_PATH.is_file() and PARQUET_TEST_PATH.is_file():
        train_df = pd.read_parquet(PARQUET_TRAIN_PATH)
        valid_df = pd.read_parquet(PARQUET_VALID_PATH)
        test_df = pd.read_parquet(PARQUET_TEST_PATH)
        print(f"Loaded full genuine FER-2013 dataset: Train={len(train_df)}, Valid={len(valid_df)}, Test={len(test_df)}")
        return train_df, valid_df, test_df, "FER-2013 (HuggingFace AutumnQiu/fer2013)"

    raise RuntimeError("FER-2013 dataset files could not be loaded or downloaded.")


def train_cnn(train_loader, val_loader, device, epochs=5, lr=1e-3):
    model = SimpleCNN(num_classes=len(CLASS_NAMES)).to(device)

    # Compute balanced class weights to address severe class imbalance (e.g., Disgust has only 436 samples)
    labels = train_loader.dataset.labels
    class_counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    total_samples = len(labels)
    class_weights = total_samples / (len(CLASS_NAMES) * np.maximum(class_counts, 1).astype(np.float32))
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"Applied class-balanced loss weights: {dict(zip(CLASS_NAMES, [round(w, 2) for w in class_weights]))}")

    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_model_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)

        # Validation-only checkpoint evaluation (held-out test set is NEVER used for checkpoint selection)
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, lbls)
                val_loss += loss.item() * imgs.size(0)
                _, preds = torch.max(outputs, 1)
                correct += (preds == lbls).sum().item()
                total += lbls.size(0)

        epoch_val_loss = val_loss / total if total > 0 else float("inf")
        epoch_val_acc = correct / total if total > 0 else 0.0
        print(f"Epoch {epoch}/{epochs} | Train Loss: {epoch_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f}")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            print(f"  --> Saved new best checkpoint based on validation loss ({best_val_loss:.4f})")

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("Restored best model checkpoint selected on validation loss.")

    return model


def evaluate_test_set(model, test_loader, device):
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_preds = []
    all_lbls = []

    start_time = time.perf_counter()
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            total_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_lbls.extend(lbls.cpu().numpy().tolist())
    eval_time = time.perf_counter() - start_time

    n_samples = len(all_lbls)
    avg_loss = total_loss / n_samples if n_samples > 0 else 0.0
    acc = float(accuracy_score(all_lbls, all_preds))
    balanced_acc = float(balanced_accuracy_score(all_lbls, all_preds))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        all_lbls, all_preds, average="macro", zero_division=0
    )

    # Per-class metrics
    prec_c, rec_c, f1_c, supp_c = precision_recall_fscore_support(
        all_lbls, all_preds, labels=list(range(len(CLASS_NAMES))), zero_division=0
    )
    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            "precision": round(float(prec_c[i]), 4),
            "recall": round(float(rec_c[i]), 4),
            "f1": round(float(f1_c[i]), 4),
            "support": int(supp_c[i]),
        }

    # Confusion matrix (7x7)
    cm = confusion_matrix(all_lbls, all_preds, labels=list(range(len(CLASS_NAMES)))).tolist()

    # Baselines
    class_counts = np.bincount(all_lbls, minlength=len(CLASS_NAMES))
    majority_acc = float(np.max(class_counts) / n_samples)
    random_acc = 1.0 / len(CLASS_NAMES)
    latency_ms = round((eval_time / n_samples) * 1000.0, 3) if n_samples > 0 else 0.0

    metrics = {
        "overall_accuracy": round(acc, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "macro_precision": round(float(prec_macro), 4),
        "macro_recall": round(float(rec_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "cross_entropy_loss": round(avg_loss, 4),
        "per_class_metrics": per_class,
        "confusion_matrix": cm,
        "majority_class_baseline": round(majority_acc, 4),
        "random_baseline": round(random_acc, 4),
        "inference_latency_ms": latency_ms,
        "total_test_samples": n_samples,
    }
    return metrics


def export_and_verify_onnx(model, sample_input, onnx_paths: list[Path]):
    model.eval()
    primary_path = onnx_paths[0]
    primary_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        sample_input,
        str(primary_path),
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        dynamo=False,
    )
    print(f"Exported ONNX model to {primary_path}")

    # Copy to secondary paths to ensure perfect parity
    for sec_path in onnx_paths[1:]:
        sec_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(primary_path, sec_path)
        print(f"Synced ONNX model to {sec_path}")

    # Verify with onnxruntime
    import onnxruntime as ort
    sess = ort.InferenceSession(str(primary_path))
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    dummy_np = sample_input.cpu().numpy()
    ort_outputs = sess.run([output_name], {input_name: dummy_np})[0]
    with torch.no_grad():
        torch_outputs = model(sample_input).cpu().numpy()

    np.testing.assert_allclose(torch_outputs, ort_outputs, rtol=1e-3, atol=1e-4)
    max_diff = float(np.max(np.abs(torch_outputs - ort_outputs)))
    print(f"ONNX equivalence check passed. Max diff between PyTorch & ONNX: {max_diff:.8f}")
    return max_diff


def create_manifests(onnx_path: Path, manifest_paths: list[Path], source_desc: str, eval_metrics: dict, n_train: int, onnx_parity_diff: float):
    sha256 = hashlib.sha256()
    with open(onnx_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    file_hash = sha256.hexdigest()

    manifest = {
        "model_name": "fer2013_simple_cnn",
        "model_version": "1.0.0",
        "dataset_source": source_desc,
        "dataset_license": "Kaggle FER-2013 / CC0: Public Domain",
        "class_names": CLASS_NAMES,
        "validation_status": "experimental",
        "input": {
            "name": "input",
            "shape": [None, 1, 48, 48],
            "dtype": "float32",
            "normalization": "div_255",
            "pixel_range": [0.0, 1.0],
        },
        "output": {
            "name": "output",
            "shape": [None, 7],
            "dtype": "float32",
            "activation": "logits (apply softmax for probabilities)",
        },
        "evaluation_metrics": {
            **eval_metrics,
            "training_samples": n_train,
            "onnx_parity_diff": onnx_parity_diff,
        },
        "sha256": file_hash,
        "ethical_limitations": (
            "Facial expression classification detects observable surface configurations "
            "only. It does NOT measure or infer candidate confidence, honesty, competence, "
            "personality, or internal emotional/psychological state. Models must not be used "
            "as an evaluative hiring filter."
        ),
    }

    for mp in manifest_paths:
        mp.parent.mkdir(parents=True, exist_ok=True)
        with open(mp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"Wrote verified manifest to {mp}")

    # Also save standalone evaluation report in data/processed/
    report_path = BASE_DIR / "data" / "processed" / "expression_evaluation_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(manifest, rf, indent=2)
    print(f"Wrote machine-readable evaluation report to {report_path}")


def main():
    print("=== Training & Exporting Full FER-2013 Expression Classification Model ===")
    train_df, val_df, test_df, source_desc = download_or_load_data()
    print(f"Data source: {source_desc}")
    print(f"Train partition: {len(train_df)} samples, Valid partition: {len(val_df)} samples, Test partition: {len(test_df)} samples")

    train_ds = FERParquetDataset(train_df)
    val_ds = FERParquetDataset(val_df)
    test_ds = FERParquetDataset(test_df)

    batch_size = 128
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # Set seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    model = train_cnn(train_loader, val_loader, device, epochs=5, lr=1e-3)

    # Strictly held-out test evaluation
    eval_metrics = evaluate_test_set(model, test_loader, device)
    print(f"\nFinal Held-Out Test Accuracy: {eval_metrics['overall_accuracy']:.4f} | Balanced: {eval_metrics['balanced_accuracy']:.4f} | Macro F1: {eval_metrics['macro_f1']:.4f}")

    dummy_input = torch.randn(1, 1, 48, 48, device=device)
    onnx_paths = [d / "fer2013.onnx" for d in MODEL_DIRS]
    manifest_paths = [d / "fer2013_manifest.json" for d in MODEL_DIRS]

    onnx_parity_diff = export_and_verify_onnx(model, dummy_input, onnx_paths)
    create_manifests(onnx_paths[0], manifest_paths, source_desc, eval_metrics, len(train_df), onnx_parity_diff)
    print("=== Training & Export Complete! ===")


if __name__ == "__main__":
    main()
