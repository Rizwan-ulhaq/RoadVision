#!/usr/bin/env python3
"""Train the GTSRB sign classifier and evaluate it on the held-out
GTSRB test split. Writes weights to models/sign_cnn.pt and metrics to
results/sign_eval.json.

Data layout expected under data/gtsrb/:
  GTSRB/Final_Training/Images/<class>/<img>.ppm
  GTSRB/Final_Test/Images/<img>.ppm  and  GT-final_test.csv
"""
import argparse, csv, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

BASE = Path(__file__).resolve().parent.parent


def load_training(root, max_per_class=None, seed=42):
    import cv2
    rng = np.random.default_rng(seed)
    X, y = [], []
    images_dir = root / "GTSRB" / "Final_Training" / "Images"
    for class_dir in sorted(images_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        files = sorted(class_dir.glob("*.ppm"))
        rng.shuffle(files)
        if max_per_class:
            files = files[:max_per_class]
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            img = cv2.cvtColor(cv2.resize(img, (32, 32)), cv2.COLOR_BGR2RGB)
            X.append(img)
            y.append(int(class_dir.name))
    return np.array(X, dtype=np.float32) / 255.0, np.array(y)


def load_test(root):
    import cv2
    gt = {}
    with open(root / "GT-final_test.csv") as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            gt[row["Filename"]] = int(row["ClassId"])
    X, y = [], []
    images_dir = root / "GTSRB" / "Final_Test" / "Images"
    for name in sorted(gt):
        img = cv2.imread(str(images_dir / name))
        if img is None:
            continue
        img = cv2.cvtColor(cv2.resize(img, (32, 32)), cv2.COLOR_BGR2RGB)
        X.append(img)
        y.append(gt[name])
    return np.array(X, dtype=np.float32) / 255.0, np.array(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--max-per-class", type=int, default=900)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    import torch
    from parktraffic.signs import _build_net, label_for
    torch.manual_seed(42)
    root = BASE / "data" / "gtsrb"
    t0 = time.time()
    X, y = load_training(root, args.max_per_class)
    print(f"training images: {len(X)}")
    # chronological-free random split for validation monitoring
    idx = np.random.default_rng(42).permutation(len(X))
    X, y = X[idx], y[idx]
    n_val = int(0.1 * len(X))
    Xtr, ytr, Xval, yval = X[n_val:], y[n_val:], X[:n_val], y[:n_val]
    model = _build_net()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.CrossEntropyLoss()
    xt = torch.tensor(Xtr.transpose(0, 3, 1, 2))
    yt = torch.tensor(ytr)
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), args.batch):
            b = perm[i:i + args.batch]
            opt.zero_grad()
            loss = loss_fn(model(xt[b]), yt[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(torch.tensor(Xval.transpose(0, 3, 1, 2))).argmax(1).numpy()
        print(f"epoch {epoch + 1}: val acc {(pv == yval).mean():.4f}")
    # held-out GTSRB test split
    Xte, yte = load_test(root)
    print(f"test images: {len(Xte)}")
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), 512):
            batch = torch.tensor(Xte[i:i + 512].transpose(0, 3, 1, 2))
            preds.append(model(batch).argmax(1).numpy())
    preds = np.concatenate(preds)
    acc = float((preds == yte).mean())
    per_class = {}
    for c in range(43):
        mask = yte == c
        if mask.sum():
            per_class[label_for(c)] = round(float((preds[mask] == c).mean()), 3)
    weak = sorted(per_class.items(), key=lambda kv: kv[1])[:5]
    models_dir = BASE / "models"
    models_dir.mkdir(exist_ok=True)
    weights = models_dir / "sign_cnn.pt"
    torch.save(model.state_dict(), weights)
    metrics = {"test_accuracy_top1": round(acc, 4), "test_images": int(len(yte)),
               "train_images": int(len(Xtr)), "epochs": args.epochs,
               "per_class_accuracy": per_class,
               "weakest_classes": [{"label": k, "accuracy": v} for k, v in weak],
               "weights": str(weights.relative_to(BASE)),
               "train_seconds": round(time.time() - t0, 1)}
    (BASE / "results").mkdir(exist_ok=True)
    (BASE / "results" / "sign_eval.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
