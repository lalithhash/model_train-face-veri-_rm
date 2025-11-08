import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image


def get_device(explicit: str | None = None) -> torch.device:
    if explicit:
        return torch.device(explicit)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def init_models(device: torch.device):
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
        emb = F.normalize(emb, p=2, dim=1)
        return emb.squeeze(0).cpu()


def main():
    parser = argparse.ArgumentParser(description="Verify whether two images are the same person")
    parser.add_argument("--img1", required=True, type=str, help="Path to first image")
    parser.add_argument("--img2", required=True, type=str, help="Path to second image")
    parser.add_argument("--config", default="models/model_config.json", type=str, help="Model config with threshold")
    parser.add_argument("--device", default=None, type=str, help="cpu or cuda (auto if omitted)")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}. Run train_verifier.py first.")
    with open(cfg_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    device = get_device(args.device)
    mtcnn, resnet = init_models(device)

    img1 = Image.open(args.img1).convert("RGB")
    img2 = Image.open(args.img2).convert("RGB")

    emb1 = to_embedding(img1, mtcnn, resnet, device)
    emb2 = to_embedding(img2, mtcnn, resnet, device)

    score = float(F.cosine_similarity(emb1.unsqueeze(0), emb2.unsqueeze(0)).item())
    thr = float(config.get("threshold", 0.6))

    is_same = score >= thr
    print(json.dumps({
        "metric": config.get("metric", "cosine"),
        "score": score,
        "threshold": thr,
        "same_person": bool(is_same)
    }, indent=2))


if __name__ == "__main__":
    main()
