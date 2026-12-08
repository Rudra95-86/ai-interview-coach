"""
Improved CNN Training Pipeline for FER-2013 Facial Expression Recognition.
Improves upon SimpleCNN by introducing:
1. 3-stage convolutional feature extractor with double conv layers, Batch Normalization, and ELU activations.
2. Moderate square-root inverse class weighting (Disgust ~3.0x instead of 9.4x) to prevent suppressing Sad and Angry.
3. Training-time random horizontal flip augmentation (doubling effective orientation diversity).
4. AdamW optimizer (lr=5e-4, weight_decay=1e-4) with Cosine Annealing learning rate schedule.
5. Strict validation-loss checkpoint selection using fer2013_valid.parquet (3,589 samples).
6. Held-out test set evaluation using fer2013_test.parquet (3,589 samples).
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

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "external"
PARQUET_TRAIN_PATH = DATA_DIR / "fer2013_train.parquet"
PARQUET_VALID_PATH = DATA_DIR / "fer2013_valid.parquet"
PARQUET_TEST_PATH = DATA_DIR / "fer2013_test.parquet"

MODEL_DIRS = [
    BASE_DIR / "models",
    BASE_DIR / "backend" / "models",
]

CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


class EmotionCNN(nn.Module):
    """
    3-Block Convolutional Architecture for 48x48 Grayscale Expression Recognition.
    """
    def __init__(self, num_classes=7):
        super().__init__()
        # Block 1: 48x48 -> 24x24
        self.conv1_1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(32)
        self.conv1_2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn1_2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.drop1 = nn.Dropout(0.2)

        # Block 2: 24x24 -> 12x12
        self.conv2_1 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(64)
        self.conv2_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn2_2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.drop2 = nn.Dropout(0.2)

        # Block 3: 12x12 -> 6x6
        self.conv3_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3_1 = nn.BatchNorm2d(128)
        self.conv3_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn3_2 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.drop3 = nn.Dropout(0.3)

        # Fully Connected Classifier
        self.fc1 = nn.Linear(128 * 6 * 6, 256)
        self.bn_fc = nn.BatchNorm1d(256)
        self.drop_fc = nn.Dropout(0.4)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = F.elu(self.bn1_1(self.conv1_1(x)))
        x = F.elu(self.bn1_2(self.conv1_2(x)))
        x = self.drop1(self.pool1(x))

        x = F.elu(self.bn2_1(self.conv2_1(x)))
        x = F.elu(self.bn2_2(self.conv2_2(x)))
        x = self.drop2(self.pool2(x))

        x = F.elu(self.bn3_1(self.conv3_1(x)))
        x = F.elu(self.bn3_2(self.conv3_2(x)))
        x = self.drop3(self.pool3(x))

        x = x.view(x.size(0), -1)
        x = F.elu(self.bn_fc(self.fc1(x)))
        x = self.drop_fc(x)
        logits = self.fc2(x)
        return logits


class AugmentedFERDataset(Dataset):
    def __init__(self, df: pd.DataFrame, is_training: bool = False):
        self.labels = df["label"].values.astype(np.int64)
        self.is_training = is_training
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
        # Shape [N, 48, 48] normalized [0, 1]
        self.images = np.stack(images_list) / 255.0

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.is_training:
            # Random horizontal flip
            if np.random.rand() > 0.5:
                img = np.fliplr(img).copy()
        tensor_img = torch.from_numpy(img[None, :, :].astype(np.float32))
        return tensor_img, torch.tensor(self.labels[idx])


def train_improved_model():
    print("=== Training Candidate Improved EmotionCNN Model ===")
    train_df = pd.read_parquet(PARQUET_TRAIN_PATH)
    val_df = pd.read_parquet(PARQUET_VALID_PATH)
    test_df = pd.read_parquet(PARQUET_TEST_PATH)

    print(f"Loaded splits: Train={len(train_df)}, Valid={len(val_df)}, Test={len(test_df)}")

    # Compute smoothed class weights: sqrt(N / (7 * N_c))
    labels = train_df["label"].values
    class_counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    total_samples = len(labels)
    raw_weights = np.sqrt(total_samples / (len(CLASS_NAMES) * np.maximum(class_counts, 1).astype(np.float32)))
    # Normalize so mean weight is 1.0
    smooth_weights = raw_weights / np.mean(raw_weights)
    print("Smoothed class-balanced weights:")
    for c, w in zip(CLASS_NAMES, smooth_weights):
        print(f"  {c:10}: {w:.3f} (support: {class_counts[CLASS_NAMES.index(c)]})")

    train_ds = AugmentedFERDataset(train_df, is_training=True)
    val_ds = AugmentedFERDataset(val_df, is_training=False)
    test_ds = AugmentedFERDataset(test_df, is_training=False)

    batch_size = 128
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    torch.manual_seed(42)
    np.random.seed(42)

    model = EmotionCNN(num_classes=len(CLASS_NAMES)).to(device)
    weights_tensor = torch.tensor(smooth_weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)

    epochs = 8
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state = None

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

        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)

        # Validation evaluation (model selection only on validation split)
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        all_val_preds, all_val_targets = [], []
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, lbls)
                val_loss += loss.item() * imgs.size(0)
                _, preds = torch.max(outputs, 1)
                correct += (preds == lbls).sum().item()
                total += lbls.size(0)
                all_val_preds.extend(preds.cpu().numpy().tolist())
                all_val_targets.extend(lbls.cpu().numpy().tolist())

        epoch_val_loss = val_loss / total
        epoch_val_acc = correct / total
        print(f"Epoch {epoch:2d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f}")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_val_acc = epoch_val_acc
            best_state = copy.deepcopy(model.state_dict())
            print(f"   >>> Checkpoint saved (val loss: {best_val_loss:.4f}, val acc: {best_val_acc:.4f})")

    print(f"\nBest Validation Loss: {best_val_loss:.4f} (Val Acc: {best_val_acc:.4f})")
    model.load_state_dict(best_state)

    # Evaluate on held-out test split
    print("\n--- Evaluating Best Checkpoint on Held-Out Test Set (3,589 samples) ---")
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    model.eval()
    test_loss = 0.0
    all_preds, all_lbls = [], []
    eval_start = time.perf_counter()
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            test_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_lbls.extend(lbls.cpu().numpy().tolist())
    eval_time = time.perf_counter() - eval_start

    n_samples = len(all_lbls)
    avg_test_loss = test_loss / n_samples
    acc = float(accuracy_score(all_lbls, all_preds))
    bal_acc = float(balanced_accuracy_score(all_lbls, all_preds))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        all_lbls, all_preds, average="macro", zero_division=0
    )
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

    cm = confusion_matrix(all_lbls, all_preds, labels=list(range(len(CLASS_NAMES)))).tolist()
    latency_ms = round((eval_time / n_samples) * 1000.0, 3)

    print(f"Overall Accuracy:  {acc:.4f} (Baseline: 0.3279)")
    print(f"Balanced Accuracy: {bal_acc:.4f} (Baseline: 0.3165)")
    print(f"Macro F1 Score:    {f1_macro:.4f} (Baseline: 0.2299)")
    print(f"Macro Precision:   {prec_macro:.4f}")
    print(f"Macro Recall:      {rec_macro:.4f}")
    print("\nPer-Class Breakdown:")
    for name, m in per_class.items():
        print(f"  {name:10}: Prec={m['precision']:.4f}, Rec={m['recall']:.4f}, F1={m['f1']:.4f}, Supp={m['support']}")

    # Only promote if improved over baseline
    if acc > 0.3279 or bal_acc > 0.3165:
        print("\nCandidate model passed verification and improved upon baseline!")
        dummy_input = torch.randn(1, 1, 48, 48, device=device)
        onnx_paths = [d / "fer2013.onnx" for d in MODEL_DIRS]
        manifest_paths = [d / "fer2013_manifest.json" for d in MODEL_DIRS]

        # Export ONNX
        primary_path = onnx_paths[0]
        torch.onnx.export(
            model,
            dummy_input,
            str(primary_path),
            opset_version=14,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            dynamo=False,
        )

        for sec in onnx_paths[1:]:
            shutil.copyfile(primary_path, sec)

        # Numerical Parity Check
        import onnxruntime as ort
        sess = ort.InferenceSession(str(primary_path))
        inp_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        ort_out = sess.run([out_name], {inp_name: dummy_input.cpu().numpy()})[0]
        with torch.no_grad():
            torch_out = model(dummy_input).cpu().numpy()
        np.testing.assert_allclose(torch_out, ort_out, rtol=1e-3, atol=1e-4)
        max_diff = float(np.max(np.abs(torch_out - ort_out)))
        print(f"ONNX parity verified. Max difference: {max_diff:.8f}")

        # Compute SHA-256
        sha256 = hashlib.sha256()
        with open(primary_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        file_hash = sha256.hexdigest()

        manifest = {
            "model_name": "fer2013_emotion_cnn",
            "model_version": "1.1.0",
            "architecture": "EmotionCNN (3-block Conv-BN-ELU with dropout and dense classifier)",
            "dataset_source": "FER-2013 (HuggingFace AutumnQiu/fer2013)",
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
                "overall_accuracy": round(acc, 4),
                "balanced_accuracy": round(bal_acc, 4),
                "macro_precision": round(float(prec_macro), 4),
                "macro_recall": round(float(rec_macro), 4),
                "macro_f1": round(float(f1_macro), 4),
                "cross_entropy_loss": round(avg_test_loss, 4),
                "per_class_metrics": per_class,
                "confusion_matrix": cm,
                "majority_class_baseline": 0.2449,
                "random_baseline": 0.1429,
                "inference_latency_ms": latency_ms,
                "total_test_samples": n_samples,
                "training_samples": len(train_df),
                "onnx_parity_diff": max_diff,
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
            with open(mp, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
            print(f"Updated manifest at {mp}")

        report_path = BASE_DIR / "data" / "processed" / "expression_evaluation_report.json"
        with open(report_path, "w", encoding="utf-8") as rf:
            json.dump(manifest, rf, indent=2)
        print(f"Updated evaluation report at {report_path}")
    else:
        print("Candidate model did not improve on baseline metrics. Preserving existing baseline.")


if __name__ == "__main__":
    train_improved_model()
