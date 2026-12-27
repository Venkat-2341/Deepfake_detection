"""Train any neural network described by a config file.

Run:  python -m src.training.train_deep small_cnn
Rerun the same command after a stop: it continues from the last finished epoch.
"""
import argparse
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from src.config import REPORTS, ROOT, load_config
from src.data.crops import SET_NAMES, load_crops
from src.data.face_dataset import make_loader
from src.data.transforms import normalise
from src.evaluation.metrics import evaluate, save_results
from src.models.registry import build_model


def seed_everything(seed):
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)


def train_one_epoch(model, loader, loss_function, optimizer, scheduler, scaler, device):
    model.train()
    total = 0.0
    for images, labels in loader:
        images = normalise(images.to(device, non_blocking=True))
        labels = labels.float().to(device, non_blocking=True)
        with torch.autocast(device, torch.float16):       # half precision: faster, less memory
            loss = loss_function(model(images), labels)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.detach()
    return (total / len(loader)).item()


@torch.inference_mode()
def predict(model, loader, device):
    """Return raw scores (logits); sigmoid turns them into P(fake)."""
    model.eval()
    scores = []
    for images, _ in loader:
        with torch.autocast(device, torch.float16):
            scores.append(model(normalise(images.to(device, non_blocking=True))).float().cpu())
    return torch.cat(scores).numpy()


def parameter_groups(model, config):
    """Pretrained networks: a gentle rate for old layers, a faster one for the head."""
    rate, factor = config["learning_rate"], config.get("head_learning_rate_factor", 1)
    if factor == 1:
        return [{"params": model.parameters(), "lr": rate}]
    return [{"params": model.backbone.parameters(), "lr": rate},
            {"params": model.head.parameters(), "lr": rate * factor}]


def fit(model, config, folder, device, train, val):
    """Train, keep the epoch with the best validation AUC, and return that AUC."""
    train_loader, val_loader = make_loader(train, config, True), make_loader(val, config, False)
    # There are twice as many fakes as real photos, so each fake counts about half.
    weight = torch.tensor((train.label == 0).sum() / (train.label == 1).sum(), device=device).float()
    loss_function = nn.BCEWithLogitsLoss(pos_weight=weight)
    groups = parameter_groups(model, config)
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, [g["lr"] for g in groups],
                                                    total_steps=config["epochs"] * len(train_loader))
    scaler = torch.amp.GradScaler(device)
    parts = {"model": model, "optimizer": optimizer, "scheduler": scheduler, "scaler": scaler}
    history, last = [], folder / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=True)
        for name, part in parts.items():
            part.load_state_dict(saved[name])
        history = saved["history"]
        print(f"resuming after epoch {len(history)}", flush=True)

    def best_epoch():
        return max(range(len(history)), key=lambda e: history[e]["val_auc"]) if history else 0

    while len(history) < config["epochs"] and len(history) - best_epoch() <= config["patience"]:
        start, epoch = time.time(), len(history)
        loss = train_one_epoch(model, train_loader, loss_function, optimizer, scheduler, scaler, device)
        auc = float(roc_auc_score(val.label, predict(model, val_loader, device)))
        history.append({"epoch": epoch + 1, "train_loss": loss, "val_auc": auc, "seconds": time.time() - start})
        print(f"epoch {epoch + 1:2d}  loss {loss:.4f}  val AUC {auc:.4f}  {time.time() - start:.0f}s", flush=True)
        if best_epoch() == epoch:
            torch.save(model.state_dict(), folder / "best.pt")
        temporary = folder / "last.tmp"
        torch.save({n: p.state_dict() for n, p in parts.items()} | {"history": history}, temporary)
        temporary.rename(last)
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    model.load_state_dict(torch.load(folder / "best.pt", map_location=device, weights_only=True))
    return history[best_epoch()]["val_auc"]


def test(name, model, config, folder, device):
    """Score every set once with the best epoch, and keep the raw scores."""
    rows, predictions = [], []
    for set_name in SET_NAMES[1:]:
        frame = load_crops(set_name)
        logits = predict(model, make_loader(frame, config, False), device)
        rows += evaluate(name, set_name, frame, 1 / (1 + np.exp(-logits.astype(float))))
        predictions.append(frame[["file", "source", "label"]].assign(set=set_name, logit=logits))
    save_results(rows)
    pd.concat(predictions).to_csv(folder / "predictions.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def best_learning_rate(name):
    trials = pd.read_csv(REPORTS / f"tuning_{name}.csv")
    return float(trials.loc[trials.val_auc.idxmax(), "learning_rate"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="file name in configs/, without .yaml")
    name = parser.parse_args().config
    config = load_config(name)
    if config["learning_rate"] == "tuned":
        config["learning_rate"] = best_learning_rate(name)
        print(f"tuned learning rate: {config['learning_rate']}", flush=True)
    assert torch.cuda.is_available(), "no GPU visible"
    torch.backends.cudnn.benchmark = True
    seed_everything(config["seed"])
    folder = ROOT / "checkpoints" / name
    folder.mkdir(parents=True, exist_ok=True)
    model = build_model(config["model"], config["model_options"]).to("cuda")
    print(f"{name}: {sum(p.numel() for p in model.parameters()):,} parameters on "
          f"{torch.cuda.get_device_name()}", flush=True)
    fit(model, config, folder, "cuda", load_crops("train"), load_crops("val"))
    test(name, model, config, folder, "cuda")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
