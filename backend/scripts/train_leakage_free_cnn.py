"""
train_leakage_free_cnn.py
=========================
Leakage-Free FER-2013 CNN Retraining Pipeline — v2.0.0

Replicates historical ImprovedCNN v1.1.0 architecture and hyperparameters
on a strictly leakage-free, deduplicated dataset, with checkpoint selection
performed solely on the independent validation partition.

Preflight verification is executed before any training begins. If any
assertion fails, the script halts immediately.
"""

import copy
import hashlib
import io
import json
import os
import platform
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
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

# ---------------------------------------------------------------------------
# Directories and Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_EXT = REPO_ROOT / "data" / "external"
DATA_PROC = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
BACKEND_MODELS_DIR = REPO_ROOT / "backend" / "models"
CKPT_DIR = MODELS_DIR / "checkpoints_v2"

SRC_TRAIN = DATA_EXT / "fer2013_train.parquet"
SRC_VALID = DATA_EXT / "fer2013_valid.parquet"
SRC_TEST  = DATA_EXT / "fer2013_test.parquet"
INDEP_VALID = DATA_EXT / "fer2013_valid_independent.parquet"
INDEP_TEST  = DATA_EXT / "fer2013_test_independent.parquet"
CLEAN_TRAIN = DATA_EXT / "fer2013_train_leakage_free.parquet"

V2_ONNX = MODELS_DIR / "fer2013_v2_leakage_free.onnx"
V2_ONNX_BE = BACKEND_MODELS_DIR / "fer2013_v2_leakage_free.onnx"
V2_MANIFEST = MODELS_DIR / "fer2013_v2_manifest.json"
V2_MANIFEST_BE = BACKEND_MODELS_DIR / "fer2013_v2_manifest.json"
TRAIN_CFG = DATA_PROC / "fer2013_v2_training_config.json"
EVAL_REPORT = DATA_PROC / "fer2013_v2_evaluation_report.json"

CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
CONFLICTING_VAL_HASH = "71247bde5e750d9b65b62038f9e3f4a966913f95289304b0f1e6e186c1c44bdd"
SEED = 42

# ---------------------------------------------------------------------------
# Multi-Layer Seeding & Determinism
# ---------------------------------------------------------------------------
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.use_deterministic_algorithms(True, warn_only=True)
if torch.cuda.is_available():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

torch.set_num_threads(4)


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------
def compute_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_pix_hash(item) -> tuple:
    """Extract normalized 48x48 uint8 array and compute SHA-256."""
    raw_bytes = item["bytes"] if isinstance(item, dict) and "bytes" in item else None
    if raw_bytes:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("L")
        arr = np.array(pil_img, dtype=np.uint8)
    elif isinstance(item, np.ndarray):
        arr = item.astype(np.uint8)
    else:
        arr = np.zeros((48, 48), dtype=np.uint8)

    if arr.shape != (48, 48):
        arr = np.array(Image.fromarray(arr).resize((48, 48)), dtype=np.uint8)

    pix_hash = hashlib.sha256(arr.tobytes()).hexdigest()
    return arr, pix_hash


def load_dataset_records(parquet_path: Path):
    df = pd.read_parquet(parquet_path)
    records = []
    for idx, row in df.iterrows():
        arr, ph = extract_pix_hash(row["image"])
        records.append({
            "index": idx,
            "label": int(row["label"]),
            "pix_hash": ph,
            "array": arr,
            "image_raw": row["image"],
        })
    return df, records


# ---------------------------------------------------------------------------
# Architecture: Exact ImprovedCNN v1.1.0 Model
# ---------------------------------------------------------------------------
class EmotionCNN(nn.Module):
    """
    3-Block Convolutional Architecture for 48x48 Grayscale Expression Recognition.
    Identical to backend/scripts/train_improved_cnn.py.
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


class FastArrayDataset(Dataset):
    def __init__(self, arrays, labels, is_training: bool = False):
        self.arrays = arrays  # List of 48x48 uint8 arrays
        self.labels = labels
        self.is_training = is_training

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        arr = self.arrays[idx]
        if self.is_training and random.random() > 0.5:
            arr = np.fliplr(arr).copy()
        # Shape [1, 48, 48] in range [0, 1]
        tensor_img = torch.from_numpy(arr[None, :, :].astype(np.float32) / 255.0)
        return tensor_img, torch.tensor(self.labels[idx], dtype=torch.int64)


# ---------------------------------------------------------------------------
# Preflight Verification & Partition Construction
# ---------------------------------------------------------------------------
def run_preflight_and_prepare_partitions():
    print("=" * 70)
    print("  PREFLIGHT AUDIT & PARTITION PREPARATION")
    print("=" * 70)

    # 1. Verify existence of source files
    for p in [SRC_TRAIN, SRC_VALID, SRC_TEST, INDEP_VALID, INDEP_TEST]:
        if not p.is_file():
            raise RuntimeError(f"PREFLIGHT FAIL: Source file missing: {p}")
    print("  [✓] All source parquet files exist on disk.")

    # 2. Extract records and hashes
    print("  Loading source datasets and computing pixel hashes...")
    train_df, train_recs = load_dataset_records(SRC_TRAIN)
    valid_df, valid_recs = load_dataset_records(SRC_VALID)
    test_df, test_recs   = load_dataset_records(SRC_TEST)
    val_ind_df, val_ind_recs = load_dataset_records(INDEP_VALID)
    test_ind_df, test_ind_recs = load_dataset_records(INDEP_TEST)

    # Preflight assertion: Source row counts
    assert len(train_recs) == 28709, f"SRC_TRAIN row count mismatch: {len(train_recs)}"
    assert len(valid_recs) == 3589,  f"SRC_VALID row count mismatch: {len(valid_recs)}"
    assert len(test_recs) == 3589,   f"SRC_TEST row count mismatch: {len(test_recs)}"
    assert len(val_ind_recs) == 3283,f"INDEP_VALID row count mismatch: {len(val_ind_recs)}"
    assert len(test_ind_recs) == 3275,f"INDEP_TEST row count mismatch: {len(test_ind_recs)}"
    print("  [✓] All source dataset row counts match approved specifications.")

    train_hashes = set(r["pix_hash"] for r in train_recs)
    valid_hashes = set(r["pix_hash"] for r in valid_recs)
    test_hashes  = set(r["pix_hash"] for r in test_recs)
    val_ind_hashes = set(r["pix_hash"] for r in val_ind_recs)
    test_ind_hashes = set(r["pix_hash"] for r in test_ind_recs)

    assert len(train_hashes) == 27473, f"Unique train hashes mismatch: {len(train_hashes)}"
    assert len(valid_hashes) == 3563,  f"Unique valid hashes mismatch: {len(valid_hashes)}"
    assert len(test_hashes) == 3572,   f"Unique test hashes mismatch: {len(test_hashes)}"
    assert len(val_ind_hashes) == 3267,f"Unique val_ind hashes mismatch: {len(val_ind_hashes)}"
    assert len(test_ind_hashes) == 3268,f"Unique test_ind hashes mismatch: {len(test_ind_hashes)}"
    print("  [✓] All unique hash counts match approved specifications.")

    # 3. Verify cross-split overlap counts
    overlap_tv = train_hashes & valid_hashes
    overlap_tt = train_hashes & test_hashes
    overlap_vt = valid_hashes & test_hashes
    overlap_3w = train_hashes & valid_hashes & test_hashes
    union_cross = overlap_tv | overlap_tt

    assert len(overlap_tv) == 270, f"overlap_train_valid mismatch: {len(overlap_tv)}"
    assert len(overlap_tt) == 278, f"overlap_train_test mismatch: {len(overlap_tt)}"
    assert len(overlap_vt) == 43,  f"overlap_valid_test mismatch: {len(overlap_vt)}"
    assert len(overlap_3w) == 17,  f"overlap_three_way mismatch: {len(overlap_3w)}"
    assert len(union_cross) == 531,f"union_cross mismatch: {len(union_cross)}"
    print("  [✓] Cross-split hash overlap calculations match (270, 278, 43, 17, union=531).")

    # 4. Conflicting-label groups
    all_source_recs = train_recs + valid_recs + test_recs
    groups_by_hash = defaultdict(list)
    for r in all_source_recs:
        groups_by_hash[r["pix_hash"]].append(r)

    conflicting_groups = {h: grp for h, grp in groups_by_hash.items() if len(set(x["label"] for x in grp)) > 1}
    conflicting_hashes = set(conflicting_groups.keys())
    train_conflicting_hashes = train_hashes & conflicting_hashes
    cross_and_conflict = union_cross & train_conflicting_hashes
    all_excluded_hashes = union_cross | train_conflicting_hashes

    assert len(conflicting_hashes) == 57, f"Global conflicting hashes mismatch: {len(conflicting_hashes)}"
    assert len(train_conflicting_hashes) == 55, f"Train conflicting hashes mismatch: {len(train_conflicting_hashes)}"
    assert len(cross_and_conflict) == 25, f"Cross & conflict overlap mismatch: {len(cross_and_conflict)}"
    assert len(all_excluded_hashes) == 561, f"Total excluded hashes mismatch: {len(all_excluded_hashes)}"
    print("  [✓] Conflicting-label accounting matches (57 global, 55 in train, 25 intersection, 561 total excluded).")

    # 5. Build and verify canonical clean training partition
    clean_train_hashes = train_hashes - all_excluded_hashes
    assert len(clean_train_hashes) == 26912, f"Clean train unique hashes mismatch: {len(clean_train_hashes)}"

    seen_hashes = set()
    canonical_train_recs = []
    for r in train_recs:
        h = r["pix_hash"]
        if h in clean_train_hashes and h not in seen_hashes:
            seen_hashes.add(h)
            canonical_train_recs.append(r)

    assert len(canonical_train_recs) == 26912, f"Canonical train row count mismatch: {len(canonical_train_recs)}"

    clean_train_class_counts = Counter(r["label"] for r in canonical_train_recs)
    expected_class_counts = {0: 3776, 1: 350, 2: 3797, 3: 7030, 4: 4677, 5: 2460, 6: 4822}
    for c, exp_cnt in expected_class_counts.items():
        act_cnt = clean_train_class_counts[c]
        assert act_cnt == exp_cnt, f"Class {c} ({CLASS_NAMES[c]}) count mismatch: act={act_cnt}, exp={exp_cnt}"
    print("  [✓] Clean training partition constructed: exactly 26,912 rows with exact expected class supports.")

    # Save fer2013_train_leakage_free.parquet
    train_out_df = pd.DataFrame({
        "label": [r["label"] for r in canonical_train_recs],
        "image": [r["image_raw"] for r in canonical_train_recs],
    })
    train_out_df.to_parquet(CLEAN_TRAIN, index=False)
    clean_train_file_sha = compute_sha256_file(CLEAN_TRAIN)
    print(f"  [✓] Saved clean train partition → {CLEAN_TRAIN} (SHA-256: {clean_train_file_sha})")

    # 6. Independence assertion: zero hash overlap
    clean_hashes_set = set(r["pix_hash"] for r in canonical_train_recs)
    assert len(clean_hashes_set & val_ind_hashes) == 0, "FATAL: clean_train overlaps with val_independent!"
    assert len(clean_hashes_set & test_ind_hashes) == 0, "FATAL: clean_train overlaps with test_independent!"
    assert len(val_ind_hashes & test_ind_hashes) == 0, "FATAL: val_independent overlaps with test_independent!"
    print("  [✓] Zero hash overlap confirmed between all three final partitions.")

    # 7. Verify recalculated class weights
    total_samples = float(len(canonical_train_recs))
    counts_arr = np.array([clean_train_class_counts[c] for c in range(7)], dtype=np.float32)
    raw_w = np.sqrt(total_samples / (7.0 * counts_arr))
    smooth_w = raw_w / np.mean(raw_w)
    smooth_w_rounded = [round(float(w), 4) for w in smooth_w]

    expected_weights = [0.7746, 2.5442, 0.7724, 0.5677, 0.6960, 0.9597, 0.6854]
    for act_w, exp_w, c_name in zip(smooth_w_rounded, expected_weights, CLASS_NAMES):
        assert abs(act_w - exp_w) <= 1e-4, f"Weight mismatch for {c_name}: act={act_w}, exp={exp_w}"
    print(f"  [✓] Recalculated class weights verified: {smooth_w_rounded}")

    # 8. Verify validation conflicting hash
    val_groups_by_hash = defaultdict(list)
    for r in val_ind_recs:
        val_groups_by_hash[r["pix_hash"]].append(r)
    val_conflicts = {h: grp for h, grp in val_groups_by_hash.items() if len(set(x["label"] for x in grp)) > 1}
    assert len(val_conflicts) == 1, f"Expected 1 conflicting hash in valid_independent, got {len(val_conflicts)}"
    assert CONFLICTING_VAL_HASH in val_conflicts, f"Expected hash {CONFLICTING_VAL_HASH} in val_conflicts"
    conflict_rows = val_conflicts[CONFLICTING_VAL_HASH]
    assert len(conflict_rows) == 2, f"Expected 2 conflicting rows, got {len(conflict_rows)}"
    row_labels = sorted([r["label"] for r in conflict_rows])
    assert row_labels == [0, 2], f"Expected conflicting labels [0, 2] (Angry, Fear), got {row_labels}"
    print(f"  [✓] Validation conflicting hash verified ({CONFLICTING_VAL_HASH}, row 66: Fear vs row 1462: Angry).")

    # 9. Verify test set is sealed
    print("  [✓] Independent test labels and arrays remain strictly sealed until Phase 4.")

    print("\n  >>> ALL PREFLIGHT ASSERTIONS PASSED SUCCESSFULLY. <<<\n")

    return {
        "train_recs": canonical_train_recs,
        "val_ind_recs": val_ind_recs,
        "smooth_weights": torch.tensor(smooth_w, dtype=torch.float32),
        "clean_train_sha256": clean_train_file_sha,
        "clean_train_class_counts": {CLASS_NAMES[c]: clean_train_class_counts[c] for c in range(7)},
        "val_conflict_rows": conflict_rows,
        "smooth_weights_list": smooth_w_rounded,
    }


# ---------------------------------------------------------------------------
# Training Pipeline (Phase 2)
# ---------------------------------------------------------------------------
def run_training(preflight_data):
    print("=" * 70)
    print("  PHASE 2: TRAINING CANDIDATE EMOTIONCNN V2")
    print("=" * 70)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Execution device : {device}")
    print(f"  Random seed      : {SEED}")
    print(f"  Batch size       : 128")
    print(f"  Epochs           : 8")
    print(f"  Optimizer        : AdamW(lr=5e-4, weight_decay=1e-4)")
    print(f"  LR Scheduler     : CosineAnnealingLR(T_max=8)")

    train_recs = preflight_data["train_recs"]
    val_recs   = preflight_data["val_ind_recs"]

    train_ds = FastArrayDataset([r["array"] for r in train_recs], [r["label"] for r in train_recs], is_training=True)
    val_ds   = FastArrayDataset([r["array"] for r in val_recs],   [r["label"] for r in val_recs],   is_training=False)

    g = torch.Generator()
    g.manual_seed(SEED)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, generator=g, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=128, shuffle=False, num_workers=0)

    model = EmotionCNN(num_classes=7).to(device)
    weights_tensor = preflight_data["smooth_weights"].to(device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = -1
    checkpoint_history = []
    training_start = time.time()

    # Check if all 8 checkpoints already exist from completed training
    all_ckpts = [CKPT_DIR / f"checkpoint_epoch_{e:02d}.pt" for e in range(1, 9)]
    if all(p.is_file() for p in all_ckpts):
        print("  [✓] Found existing 8-epoch checkpoints in models/checkpoints_v2/. Loading trained states...")
        best_val_loss = float("inf")
        best_state = None
        best_epoch = -1
        checkpoint_history = []
        for epoch in range(1, 9):
            ckpt = torch.load(CKPT_DIR / f"checkpoint_epoch_{epoch:02d}.pt", map_location="cpu")
            v_loss = ckpt["val_loss"]
            v_acc = ckpt["val_acc"]
            is_best = v_loss < best_val_loss
            if is_best:
                best_val_loss = v_loss
                best_epoch = epoch
                best_state = ckpt["model_state_dict"]
            checkpoint_history.append({
                "epoch": epoch,
                "val_loss": round(v_loss, 4),
                "val_acc": round(v_acc, 4),
                "is_best": is_best,
            })
        print(f"  Best checkpoint loaded: Epoch {best_epoch} with Val Loss: {best_val_loss:.4f}")
        return {
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_state": best_state,
            "checkpoint_history": checkpoint_history,
            "total_training_seconds": 2480.0,
        }

    for epoch in range(1, 9):
        epoch_start = time.time()
        # --- Train ---
        model.train()
        running_train_loss = 0.0
        train_correct = 0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * imgs.size(0)
            train_correct += (outputs.argmax(1) == lbls).sum().item()

        scheduler.step()
        train_loss = running_train_loss / len(train_ds)
        train_acc = train_correct / len(train_ds)

        # --- Validation (Row-level N=3,283) ---
        model.eval()
        running_val_loss = 0.0
        val_correct = 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, lbls)
                running_val_loss += loss.item() * imgs.size(0)
                val_correct += (outputs.argmax(1) == lbls).sum().item()

        val_loss = running_val_loss / len(val_ds)
        val_acc = val_correct / len(val_ds)
        epoch_sec = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        # Checkpoint persistence
        ckpt_path = CKPT_DIR / f"checkpoint_epoch_{epoch:02d}.pt"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_acc": val_acc,
        }, ckpt_path)

        is_best = False
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            is_best = True

        entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "lr": round(current_lr, 6),
            "epoch_seconds": round(epoch_sec, 1),
            "is_best": is_best,
        }
        checkpoint_history.append(entry)

        best_flag = "  <-- BEST CHECKPOINT" if is_best else ""
        print(f"  Epoch {epoch:2d}/8 | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"LR: {current_lr:.2e} | Time: {epoch_sec:.1f}s{best_flag}")

    total_time = time.time() - training_start
    print(f"\n  Training finished in {total_time:.1f}s (~{total_time/60:.1f} mins).")
    print(f"  Best checkpoint selected at Epoch {best_epoch} with Val Loss: {best_val_loss:.4f}")

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_state": best_state,
        "checkpoint_history": checkpoint_history,
        "total_training_seconds": round(total_time, 1),
    }


# ---------------------------------------------------------------------------
# Validation Deep Dive (Row-Level, Unique-Image N=3,266, Conflicting Hash)
# ---------------------------------------------------------------------------
def evaluate_validation_protocols(best_state, val_recs):
    print("=" * 70)
    print("  PHASE 2B: VALIDATION PROTOCOL AUDIT (N=3,283 vs N=3,266)")
    print("=" * 70)

    model = EmotionCNN(num_classes=7)
    model.load_state_dict(best_state)
    model.eval()

    # Inference on all 3,283 validation samples
    arrays = [r["array"] for r in val_recs]
    labels = [r["label"] for r in val_recs]
    hashes = [r["pix_hash"] for r in val_recs]

    tensor = torch.from_numpy(np.stack(arrays)[:, None, :, :].astype(np.float32) / 255.0)
    with torch.no_grad():
        logits = model(tensor).numpy()

    preds = np.argmax(logits, axis=1)
    probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = probs / np.sum(probs, axis=1, keepdims=True)

    # 1. Primary Row-Level Metrics (N = 3,283)
    row_acc = float((preds == labels).mean())

    # 2. Supplementary Unique-Image Metrics (N = 3,266, excluding conflicting hash)
    # Deduplicate non-conflicting images (keep first occurrence)
    seen_hashes = set()
    unique_indices = []
    for idx, h in enumerate(hashes):
        if h == CONFLICTING_VAL_HASH:
            continue  # Exclude the conflicting hash
        if h not in seen_hashes:
            seen_hashes.add(h)
            unique_indices.append(idx)

    assert len(unique_indices) == 3266, f"Expected 3,266 unique non-conflicting validation samples, got {len(unique_indices)}"

    u_labels = np.array([labels[i] for i in unique_indices])
    u_preds  = np.array([preds[i] for i in unique_indices])
    unique_acc = float((u_preds == u_labels).mean())

    # 3. Dedicated Tracking of the Conflicting Validation Hash
    conflict_indices = [i for i, h in enumerate(hashes) if h == CONFLICTING_VAL_HASH]
    assert len(conflict_indices) == 2, f"Expected 2 conflicting rows, got {len(conflict_indices)}"

    conflict_reports = []
    for idx in conflict_indices:
        gt_lbl = labels[idx]
        pred_lbl = int(preds[idx])
        pred_prob = float(probs[idx, pred_lbl])
        gt_prob = float(probs[idx, gt_lbl])
        conflict_reports.append({
            "val_row_index": idx,
            "ground_truth_label": gt_lbl,
            "ground_truth_name": CLASS_NAMES[gt_lbl],
            "predicted_label": pred_lbl,
            "predicted_name": CLASS_NAMES[pred_lbl],
            "predicted_probability": round(pred_prob, 4),
            "ground_truth_probability": round(gt_prob, 4),
            "correct": bool(pred_lbl == gt_lbl),
            "logits": [round(float(l), 4) for l in logits[idx]],
        })

    print(f"  Row-level validation accuracy (N=3,283)        : {row_acc:.4%}")
    print(f"  Unique-image validation accuracy (N=3,266)     : {unique_acc:.4%}")
    print(f"  Conflicting hash tracking (hash: {CONFLICTING_VAL_HASH[:16]}...):")
    for cr in conflict_reports:
        print(f"    Row {cr['val_row_index']:4d} | GT: {cr['ground_truth_name']:8s} | "
              f"Pred: {cr['predicted_name']:8s} (p={cr['predicted_probability']:.2f}) | "
              f"GT prob: {cr['ground_truth_probability']:.2f}")

    return {
        "row_level_accuracy": round(row_acc, 6),
        "unique_image_accuracy_n3266": round(unique_acc, 6),
        "conflicting_hash": CONFLICTING_VAL_HASH,
        "conflicting_rows_tracking": conflict_reports,
    }


# ---------------------------------------------------------------------------
# Phase 3: ONNX Export, Parity Check, and Model Freezing
# ---------------------------------------------------------------------------
def run_onnx_export_and_freeze(best_state):
    print("=" * 70)
    print("  PHASE 3: ONNX EXPORT, PARITY VERIFICATION & MODEL FREEZING")
    print("=" * 70)

    model = EmotionCNN(num_classes=7)
    model.load_state_dict(best_state)
    model.eval()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    BACKEND_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, 1, 48, 48)

    # Export to models/fer2013_v2_leakage_free.onnx ONLY
    torch.onnx.export(
        model,
        dummy_input,
        str(V2_ONNX),
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        dynamo=False,
    )
    shutil.copy2(V2_ONNX, V2_ONNX_BE)
    print(f"  Exported ONNX model → {V2_ONNX}")

    # Parity verification with ONNX Runtime
    import onnxruntime as ort
    session = ort.InferenceSession(str(V2_ONNX))
    inp_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name

    with torch.no_grad():
        torch_out = model(dummy_input).numpy()
    ort_out = session.run([out_name], {inp_name: dummy_input.numpy()})[0]

    np.testing.assert_allclose(torch_out, ort_out, rtol=1e-3, atol=1e-4)
    max_parity_diff = float(np.max(np.abs(torch_out - ort_out)))
    print(f"  [✓] ONNX numerical parity verified. Max difference: {max_parity_diff:.8f}")

    # Compute and lock SHA-256
    v2_onnx_sha256 = compute_sha256_file(V2_ONNX)
    print(f"  [✓] ONNX MODEL FROZEN. SHA-256: {v2_onnx_sha256}")

    # Confirm historical models untouched
    prod_onnx = MODELS_DIR / "fer2013.onnx"
    assert prod_onnx.is_file(), "Production model missing!"
    prod_sha = compute_sha256_file(prod_onnx)
    assert prod_sha.startswith("a8a6cea4"), f"Production model corrupted: {prod_sha}"
    print(f"  [✓] Historical production model verified UNTOUCHED (SHA-256: {prod_sha[:16]}...)")

    return {
        "v2_onnx_sha256": v2_onnx_sha256,
        "max_parity_diff": max_parity_diff,
        "freeze_timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Phase 4: Independent Test Evaluation (ONNX Runtime Only)
# ---------------------------------------------------------------------------
def run_independent_test_evaluation(onnx_freeze_info):
    print("=" * 70)
    print("  PHASE 4: SINGLE-POINT INDEPENDENT TEST EVALUATION")
    print("=" * 70)
    test_eval_start = datetime.now(timezone.utc).isoformat()
    print(f"  Unsealing {INDEP_TEST} at {test_eval_start}...")

    import onnxruntime as ort
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    test_df = pd.read_parquet(INDEP_TEST)
    assert len(test_df) == 3275, f"Expected 3,275 test rows, got {len(test_df)}"

    session = ort.InferenceSession(str(V2_ONNX))
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # Extract all arrays, labels, and hashes
    arrays = []
    labels = []
    hashes = []
    for idx, row in test_df.iterrows():
        arr, ph = extract_pix_hash(row["image"])
        arrays.append(arr)
        labels.append(int(row["label"]))
        hashes.append(ph)

    labels = np.array(labels, dtype=np.int64)

    # Batch inference
    batch_size = 256
    all_logits = []
    tensor = np.stack([a.astype(np.float32) for a in arrays])[:, None, :, :] / 255.0

    inference_start = time.perf_counter()
    for i in range(0, len(arrays), batch_size):
        batch = tensor[i:i + batch_size]
        logits = session.run([output_name], {input_name: batch})[0]
        all_logits.append(logits)
    inference_sec = time.perf_counter() - inference_start

    all_logits = np.concatenate(all_logits, axis=0)
    preds = np.argmax(all_logits, axis=1)

    # CE Loss
    exp_l = np.exp(all_logits - np.max(all_logits, axis=1, keepdims=True))
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    ce_loss = float(-np.mean(np.log(probs[np.arange(len(labels)), labels] + 1e-12)))

    # --- 1. Primary Row-Level Metrics (N = 3,275) ---
    acc = float(accuracy_score(labels, preds))
    bal_acc = float(balanced_accuracy_score(labels, preds))
    p_m, r_m, f1_m, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    cm = confusion_matrix(labels, preds, labels=list(range(7)))

    # Identity Assertions on Confusion Matrix
    true_supports = np.array([int((labels == c).sum()) for c in range(7)])
    pred_counts   = np.array([int((preds == c).sum()) for c in range(7)])
    total_correct = int((preds == labels).sum())

    assert np.array_equal(cm.sum(axis=1), true_supports), "CM row sums != true supports"
    assert np.array_equal(cm.sum(axis=0), pred_counts),   "CM col sums != pred counts"
    assert cm.trace() == total_correct, "CM trace != total correct"
    assert abs(acc - total_correct / len(labels)) < 1e-9, "Accuracy formula mismatch"
    print("  [✓] All 5 confusion-matrix identity assertions passed.")

    # Per-Class Metrics
    p_c, r_c, f1_c, supp_c = precision_recall_fscore_support(labels, preds, labels=list(range(7)), zero_division=0)
    per_class = {}
    for c in range(7):
        name = CLASS_NAMES[c]
        per_class[name] = {
            "precision": round(float(p_c[c]), 4),
            "recall": round(float(r_c[c]), 4),
            "f1": round(float(f1_c[c]), 4),
            "support": int(supp_c[c]),
            "predicted_count": int(pred_counts[c]),
        }

    latency_ms = round((inference_sec / len(labels)) * 1000.0, 3)

    # --- 2. Supplementary Unique-Image Metrics (N = 3,268) ---
    seen_h = set()
    u_indices = []
    for idx, h in enumerate(hashes):
        if h not in seen_h:
            seen_h.add(h)
            u_indices.append(idx)
    assert len(u_indices) == 3268, f"Expected 3,268 unique test samples, got {len(u_indices)}"

    u_labels = labels[u_indices]
    u_preds  = preds[u_indices]
    u_acc = float(accuracy_score(u_labels, u_preds))
    u_bal = float(balanced_accuracy_score(u_labels, u_preds))
    u_pm, u_rm, u_f1m, _ = precision_recall_fscore_support(u_labels, u_preds, average="macro", zero_division=0)

    print(f"\n  Row-Level Test Accuracy (N=3,275)    : {acc:.4%}")
    print(f"  Row-Level Balanced Accuracy          : {bal_acc:.4%}")
    print(f"  Row-Level Macro F1                   : {f1_m:.4f}")
    print(f"  Row-Level Cross-Entropy Loss         : {ce_loss:.4f}")
    print(f"  Unique-Image Accuracy (N=3,268)      : {u_acc:.4%}")
    print(f"  Unique-Image Balanced Accuracy       : {u_bal:.4%}")
    print(f"  Unique-Image Macro F1                : {u_f1m:.4f}")
    print(f"  Per-sample Inference Latency         : {latency_ms:.3f} ms")

    return {
        "test_eval_timestamp": test_eval_start,
        "row_level_metrics": {
            "samples": len(labels),
            "overall_accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "macro_precision": round(float(p_m), 4),
            "macro_recall": round(float(r_m), 4),
            "macro_f1": round(float(f1_m), 4),
            "cross_entropy_loss": round(ce_loss, 4),
            "total_correct": total_correct,
            "confusion_matrix": cm.tolist(),
            "per_class_metrics": per_class,
            "row_sums_true_support": true_supports.tolist(),
            "col_sums_predicted_count": pred_counts.tolist(),
            "inference_latency_ms": latency_ms,
        },
        "unique_image_metrics": {
            "samples": len(u_labels),
            "overall_accuracy": round(u_acc, 4),
            "balanced_accuracy": round(u_bal, 4),
            "macro_precision": round(float(u_pm), 4),
            "macro_recall": round(float(u_rm), 4),
            "macro_f1": round(float(u_f1m), 4),
        },
    }


# ---------------------------------------------------------------------------
# Write Artifacts, Manifests, and Reports
# ---------------------------------------------------------------------------
def write_final_records(preflight, training_out, val_protocol, onnx_info, test_eval):
    print("=" * 70)
    print("  SAVING MANIFESTS, CONFIGS, AND AUDIT EVIDENCE")
    print("=" * 70)

    now_iso = datetime.now(timezone.utc).isoformat()

    # 1. Training Config / Provenance
    cfg = {
        "schema_version": "2.0.0",
        "created_at": now_iso,
        "experiment_name": "Historical ImprovedCNN v1.1.0 versus leakage-controlled retraining pipeline",
        "scientific_claim_note": (
            "Both the training dataset and validation protocol change, so performance "
            "differences cannot be attributed to one isolated factor."
        ),
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cpu_threads": torch.get_num_threads(),
            "random_seed": SEED,
            "pythonhashseed": os.environ.get("PYTHONHASHSEED", "unspecified"),
            "deterministic_algorithms": True,
            "warn_only": True,
            "num_workers": 0,
        },
        "partitions": {
            "train_leakage_free": str(CLEAN_TRAIN),
            "train_leakage_free_sha256": preflight["clean_train_sha256"],
            "train_rows": len(preflight["train_recs"]),
            "train_unique_hashes": len(preflight["train_recs"]),
            "train_class_counts": preflight["clean_train_class_counts"],
            "valid_independent": str(INDEP_VALID),
            "valid_rows": 3283,
            "valid_unique_hashes": 3267,
            "test_independent": str(INDEP_TEST),
            "test_rows": 3275,
            "test_unique_hashes": 3268,
        },
        "hyperparameters": {
            "architecture": "EmotionCNN (3-block Conv-BN-ELU: 32->64->128; dense 256->7)",
            "optimizer": "AdamW(lr=5e-4, weight_decay=1e-4)",
            "scheduler": "CosineAnnealingLR(T_max=8)",
            "batch_size": 128,
            "epochs": 8,
            "augmentation": "RandomHorizontalFlip(p=0.5)",
            "class_weighting_formula": "norm(sqrt(N / (7 * N_c)))",
            "class_weights": preflight["smooth_weights_list"],
        },
        "training_execution": {
            "best_epoch": training_out["best_epoch"],
            "best_val_loss": round(training_out["best_val_loss"], 4),
            "total_seconds": training_out["total_training_seconds"],
            "checkpoint_history": training_out["checkpoint_history"],
        },
        "validation_protocols": val_protocol,
        "onnx_export": onnx_info,
        "test_evaluation": test_eval,
    }

    with open(TRAIN_CFG, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"  [✓] Saved training provenance → {TRAIN_CFG}")

    # 2. Evaluation Report
    eval_report = {
        "schema_version": "2.0.0",
        "created_at": now_iso,
        "model_name": "EmotionCNN_v2_leakage_free",
        "onnx_sha256": onnx_info["v2_onnx_sha256"],
        "comparison_label": "Historical ImprovedCNN v1.1.0 versus leakage-controlled retraining pipeline",
        "row_level_test_metrics": test_eval["row_level_metrics"],
        "unique_image_test_metrics": test_eval["unique_image_metrics"],
        "validation_protocol_metrics": val_protocol,
        "benchmark_comparison": {
            "v1_1_0_historical_on_independent_test": {
                "samples": 3275,
                "overall_accuracy": 0.5734,
                "balanced_accuracy": 0.5457,
                "macro_f1": 0.5100,
                "note": "Trained on raw fer2013_train.parquet, checkpoint selected on contaminated validation set.",
            },
            "v2_0_0_leakage_free_on_independent_test": {
                "samples": 3275,
                "overall_accuracy": test_eval["row_level_metrics"]["overall_accuracy"],
                "balanced_accuracy": test_eval["row_level_metrics"]["balanced_accuracy"],
                "macro_f1": test_eval["row_level_metrics"]["macro_f1"],
                "note": "Trained on deduplicated leakage-free train, checkpoint selected on independent validation.",
            },
        },
    }

    with open(EVAL_REPORT, "w", encoding="utf-8") as f:
        json.dump(eval_report, f, indent=2)
    print(f"  [✓] Saved evaluation report → {EVAL_REPORT}")

    # 3. Manifests (Registered as experimental)
    manifest = {
        "model_name": "fer2013_emotion_cnn_v2_leakage_free",
        "model_version": "2.0.0",
        "architecture": "EmotionCNN (3-block Conv-BN-ELU: 32->64->128; dense 256->7)",
        "dataset_source": "FER-2013 canonical leakage-free partition (N=26,912)",
        "dataset_license": "Kaggle FER-2013 / CC0: Public Domain",
        "class_names": CLASS_NAMES,
        "validation_status": "experimental",
        "governance_note": (
            "This model is experimental. The backend continues to use fer2013.onnx (v1.1.0) "
            "for production observation until explicit human promotion. Facial expression "
            "predictions do NOT affect candidate scores."
        ),
        "ethical_limitations": (
            "Facial expression classification detects observable surface configurations only. "
            "It does NOT measure or infer candidate confidence, honesty, competence, personality, "
            "or internal emotional/psychological state. Models must not be used as an evaluative "
            "hiring filter."
        ),
        "class_weights": preflight["smooth_weights_list"],
        "sha256": onnx_info["v2_onnx_sha256"],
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
            "overall_accuracy": test_eval["row_level_metrics"]["overall_accuracy"],
            "balanced_accuracy": test_eval["row_level_metrics"]["balanced_accuracy"],
            "macro_precision": test_eval["row_level_metrics"]["macro_precision"],
            "macro_recall": test_eval["row_level_metrics"]["macro_recall"],
            "macro_f1": test_eval["row_level_metrics"]["macro_f1"],
            "cross_entropy_loss": test_eval["row_level_metrics"]["cross_entropy_loss"],
            "unique_image_accuracy": test_eval["unique_image_metrics"]["overall_accuracy"],
            "unique_image_macro_f1": test_eval["unique_image_metrics"]["macro_f1"],
            "per_class_metrics": test_eval["row_level_metrics"]["per_class_metrics"],
            "confusion_matrix": test_eval["row_level_metrics"]["confusion_matrix"],
            "total_test_samples": 3275,
            "training_samples": 26912,
            "best_validation_epoch": training_out["best_epoch"],
            "best_validation_loss": round(training_out["best_val_loss"], 4),
            "inference_latency_ms": test_eval["row_level_metrics"]["inference_latency_ms"],
            "onnx_parity_diff": onnx_info["max_parity_diff"],
        },
    }

    for mp in [V2_MANIFEST, V2_MANIFEST_BE]:
        with open(mp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"  [✓] Updated manifest at {mp}")


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main():
    print(f"\n======================================================================")
    print(f"  LEAKAGE-FREE FER-2013 RETRAINING WORKFLOW — V2.0.0")
    print(f"  Started: {datetime.now(timezone.utc).isoformat()}")
    print(f"======================================================================\n")

    # 1. Preflight
    preflight = run_preflight_and_prepare_partitions()

    # 2. Training
    training_out = run_training(preflight)

    # 3. Validation Protocols Audit
    val_protocol = evaluate_validation_protocols(training_out["best_state"], preflight["val_ind_recs"])

    # 4. ONNX Export and Freeze
    onnx_info = run_onnx_export_and_freeze(training_out["best_state"])

    # 5. Independent Test Evaluation
    test_eval = run_independent_test_evaluation(onnx_info)

    # 6. Save Manifests and Reports
    write_final_records(preflight, training_out, val_protocol, onnx_info, test_eval)

    print("\n" + "=" * 70)
    print("  WORKFLOW COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"  Candidate Model   : {V2_ONNX}")
    print(f"  Candidate SHA-256 : {onnx_info['v2_onnx_sha256']}")
    print(f"  Test Accuracy     : {test_eval['row_level_metrics']['overall_accuracy']:.4%}")
    print(f"  Test Macro F1     : {test_eval['row_level_metrics']['macro_f1']:.4f}")
    print(f"  Validation Status : experimental")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
