import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
from sklearn.datasets import fetch_lfw_pairs
from tqdm import tqdm


def ensure_models_dir(base_dir: Path) -> Path:
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def get_device(explicit: str | None = None) -> torch.device:
    if explicit:
        return torch.device(explicit)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def init_models(device: torch.device):
    # Face detector/aligner and embedding network
    mtcnn = MTCNN(image_size=160, margin=20, post_process=True, device=device)
    resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    return mtcnn, resnet


def to_embedding(img: Image.Image, mtcnn: MTCNN, resnet: InceptionResnetV1, device: torch.device) -> torch.Tensor:
    with torch.no_grad():
        face = mtcnn(img)
        if face is None:
            # Fallback: simple resize + normalization to [-1, 1]
            img = img.convert("RGB").resize((160, 160))
            x = torch.from_numpy(np.asarray(img)).float() / 255.0  # HWC in [0,1]
            x = x.permute(2, 0, 1)  # CHW
            x = (x - 0.5) / 0.5  # [-1, 1]
            face = x
        if face.ndim == 3:
            face = face.unsqueeze(0)
        emb = resnet(face.to(device))  # (1, 512)
        emb = F.normalize(emb, p=2, dim=1)  # unit-normalize for cosine
        return emb.squeeze(0).cpu()  # (512,)


def extract_scores_and_labels(ds, mtcnn, resnet, device: torch.device, max_pairs: int | None = None):
    # sklearn>=1.4 uses `pairs`; older versions used `images`
    images = getattr(ds, "pairs", None)
    if images is None:
        images = getattr(ds, "images")  # shape: (n_samples, 2, H, W, C)
    targets = ds.target  # ints
    target_names = [str(t) for t in ds.target_names]

    # Figure out which label corresponds to "Same" pairs
    same_label_idx = None
    for i, name in enumerate(target_names):
        if "same" in name.lower():
            same_label_idx = i
            break
    if same_label_idx is None:
        # Fallback heuristic: assume the larger index corresponds to "Same person"
        same_label_idx = int(np.max(targets))

    n = len(images) if max_pairs is None or max_pairs <= 0 else min(len(images), int(max_pairs))

    scores = []
    labels = []
    for i in tqdm(range(n), desc="Embedding LFW pairs", unit="pair"):
        a1 = images[i, 0]
        a2 = images[i, 1]
        # Ensure uint8 HWC in [0,255]
        if a1.dtype != np.uint8:
            a1 = np.clip(a1, 0.0, 1.0)
            a1 = (a1 * 255.0).astype(np.uint8)
        if a2.dtype != np.uint8:
            a2 = np.clip(a2, 0.0, 1.0)
            a2 = (a2 * 255.0).astype(np.uint8)
        if a1.ndim == 2:
            a1 = np.stack([a1] * 3, axis=-1)
        if a2.ndim == 2:
            a2 = np.stack([a2] * 3, axis=-1)
        img1 = Image.fromarray(a1)
        img2 = Image.fromarray(a2)
        emb1 = to_embedding(img1, mtcnn, resnet, device)
        emb2 = to_embedding(img2, mtcnn, resnet, device)
        score = F.cosine_similarity(emb1.unsqueeze(0), emb2.unsqueeze(0)).item()
        scores.append(score)
        labels.append(1 if targets[i] == same_label_idx else 0)

    scores = np.array(scores, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)
    return scores, labels


def find_best_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    # Evaluate accuracy at all unique thresholds (and small margins)
    # For cosine similarity, higher means more similar. Predict same if score >= thr
    uniq = np.unique(scores)
    # Add slight margins at extremes
    candidates = np.concatenate([
        [uniq.min() - 1e-6],
        uniq,
        [uniq.max() + 1e-6],
    ])

    best_acc = -1.0
    best_thr = 0.0
    for thr in candidates:
        preds = (scores >= thr).astype(np.int32)
        acc = (preds == labels).mean()
        if acc > best_acc:
            best_acc = acc
            best_thr = thr
    return float(best_thr), float(best_acc)


def evaluate(scores: np.ndarray, labels: np.ndarray, thr: float) -> dict:
    preds = (scores >= thr).astype(np.int32)
    acc = float((preds == labels).mean())
    # Simple precision/recall/F1 for positive class (same=1)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def main():
    parser = argparse.ArgumentParser(description="Train a face verification threshold on LFW pairs")
    parser.add_argument("--device", default=None, type=str, help="cpu or cuda (auto if omitted)")
    parser.add_argument("--max-train-pairs", default=0, type=int, help="Limit number of train pairs (0=all)")
    parser.add_argument("--max-test-pairs", default=0, type=int, help="Limit number of test pairs (0=all)")
    parser.add_argument("--output", default="models/model_config.json", type=str, help="Where to save the config")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    models_dir = ensure_models_dir(base_dir)

    device = get_device(args.device)
    print(f"Using device: {device}")

    mtcnn, resnet = init_models(device)

    print("Downloading/loading LFW pairs (train/test)...")
    ds_train = fetch_lfw_pairs(subset="train", color=True, resize=0.5, download_if_missing=True)
    ds_test = fetch_lfw_pairs(subset="test", color=True, resize=0.5, download_if_missing=True)

    print("Extracting train scores...")
    tr_scores, tr_labels = extract_scores_and_labels(
        ds_train, mtcnn, resnet, device, max_pairs=args.max_train_pairs if args.max_train_pairs > 0 else None
    )

    print("Fitting best threshold on train...")
    thr, tr_acc = find_best_threshold(tr_scores, tr_labels)
    print(f"Best train threshold: {thr:.4f} | Train accuracy: {tr_acc*100:.2f}%")

    print("Evaluating on test set...")
    te_scores, te_labels = extract_scores_and_labels(
        ds_test, mtcnn, resnet, device, max_pairs=args.max_test_pairs if args.max_test_pairs > 0 else None
    )
    metrics = evaluate(te_scores, te_labels, thr)
    print(
        "Test metrics -> "
        f"acc: {metrics['accuracy']*100:.2f}% | "
        f"prec: {metrics['precision']*100:.2f}% | "
        f"recall: {metrics['recall']*100:.2f}% | "
        f"f1: {metrics['f1']*100:.2f}%"
    )

    # Save config
    config = {
        "metric": "cosine",
        "threshold": thr,
        "backbone": "facenet-pytorch InceptionResnetV1 (vggface2)",
        "image_size": 160,
        "train_accuracy": tr_acc,
        "test_metrics": metrics,
    }

    out_path = (base_dir / args.output) if not os.path.isabs(args.output) else Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"Saved config to: {out_path}")


if __name__ == "__main__":
    main()
