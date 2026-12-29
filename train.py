"""Train ResNet18 or MobileNetV2 on EuroSAT (RGB) with transfer learning.

    python train.py --arch resnet18
"""
import argparse
import copy
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

from model import ARCHS, build_model, head
from preprocess import augment, to_tensor


class Tiles(Dataset):
    def __init__(self, samples, train=False):
        self.samples, self.train = samples, train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if self.train:
            img = augment(img)
        return to_tensor(img), label


def stratified_split(samples, seed, val=0.15, test=0.15):
    """Split each class separately so all three sets keep the same class mix."""
    rng = random.Random(seed)
    by_class = {}
    for s in samples:
        by_class.setdefault(s[1], []).append(s)
    tr, va, te = [], [], []
    for items in by_class.values():
        rng.shuffle(items)
        nv, nt = int(len(items) * val), int(len(items) * test)
        va += items[:nv]
        te += items[nv:nv + nt]
        tr += items[nv + nt:]
    return tr, va, te


@torch.no_grad()
def evaluate(model, loader, n, device):
    model.eval()
    cm = np.zeros((n, n), dtype=np.int64)  # rows = true, columns = predicted
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu().numpy()
        np.add.at(cm, (y.numpy(), pred), 1)
    return float(cm.trace() / cm.sum()), cm


def run_epoch(model, loader, opt, device, frozen):
    model.train()
    if frozen:  # keep frozen BatchNorm statistics unchanged
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
    loss_fn = nn.CrossEntropyLoss()
    total = count = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        total += loss.item() * len(y)
        count += len(y)
    return total / count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=ARCHS, default="resnet18")
    p.add_argument("--data-dir", help="folder with one sub-folder per class; "
                   "if omitted, EuroSAT is downloaded to ./data")
    p.add_argument("--head-epochs", type=int, default=2)
    p.add_argument("--finetune-epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, help="use only N images (quick test)")
    p.add_argument("--no-pretrained", action="store_true", help="for offline testing only")
    p.add_argument("--out", default="checkpoints/model.pt")
    a = p.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = (datasets.ImageFolder(a.data_dir) if a.data_dir
          else datasets.EuroSAT("data", download=True))
    samples = list(ds.samples)
    if a.limit:
        random.Random(a.seed).shuffle(samples)
        samples = samples[:a.limit]
    classes, n = ds.classes, len(ds.classes)
    tr, va, te = stratified_split(samples, a.seed)
    print(f"{device} | {n} classes | train {len(tr)}, val {len(va)}, test {len(te)}")

    loader = lambda s, train: DataLoader(Tiles(s, train), a.batch_size, shuffle=train,
                                         num_workers=a.workers)
    tr_dl, va_dl, te_dl = loader(tr, True), loader(va, False), loader(te, False)
    model = build_model(a.arch, n, pretrained=not a.no_pretrained).to(device)

    best_acc, best_state, history = -1.0, None, []
    # Stage 1 trains only the new classifier; stage 2 fine-tunes the whole network.
    for stage, epochs, lr in (("head", a.head_epochs, 1e-3),
                              ("finetune", a.finetune_epochs, 1e-4)):
        if not epochs:
            continue
        frozen = stage == "head"
        for param in model.parameters():
            param.requires_grad = not frozen
        for param in head(model, a.arch).parameters():
            param.requires_grad = True
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for e in range(epochs):
            loss = run_epoch(model, tr_dl, opt, device, frozen)
            sched.step()
            acc, _ = evaluate(model, va_dl, n, device)
            history.append({"stage": stage, "epoch": e + 1, "loss": loss, "val_acc": acc})
            print(f"{stage} {e + 1}/{epochs}  loss {loss:.4f}  val_acc {acc:.4f}")
            if acc > best_acc:
                best_acc, best_state = acc, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_acc, cm = evaluate(model, te_dl, n, device)  # test set is used only once
    tp = cm.diagonal().astype(float)
    precision = tp / np.maximum(cm.sum(0), 1)
    recall = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    report = {c: {"precision": float(precision[i]), "recall": float(recall[i]),
                  "f1": float(f1[i])} for i, c in enumerate(classes)}
    print(f"TEST accuracy {test_acc:.4f}  macro-F1 {f1.mean():.4f}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics = {"test_accuracy": float(test_acc), "macro_f1": float(f1.mean()),
               "per_class": report, "confusion_matrix": cm.tolist(), "history": history}
    torch.save({"arch": a.arch, "classes": classes, "state_dict": model.state_dict(),
                "metrics": metrics}, out)
    out.with_suffix(".json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
