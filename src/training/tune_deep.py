"""Try several learning rates in short runs and record validation AUC.

Run before train_deep:  python -m src.training.tune_deep resnet50
"""
import argparse

import pandas as pd
import torch

from src.config import REPORTS, ROOT, load_config
from src.data.crops import load_crops
from src.models.registry import build_model
from src.training.train_deep import fit, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    name = parser.parse_args().config
    config = load_config(name)
    search = config["tuning"]
    torch.backends.cudnn.benchmark = True
    train, val = load_crops("train"), load_crops("val")
    people = train.person.drop_duplicates().sample(frac=search["train_fraction"], random_state=config["seed"])
    train = train[train.person.isin(people)]
    trials = []
    for rate in search["learning_rates"]:
        seed_everything(config["seed"])
        print(f"{name}: learning rate {rate}", flush=True)
        folder = ROOT / "checkpoints" / "tuning" / f"{name}_{rate}"
        folder.mkdir(parents=True, exist_ok=True)
        trial = config | {"learning_rate": rate, "epochs": search["epochs"]}
        model = build_model(config["model"], config["model_options"]).to("cuda")
        trials.append({"learning_rate": rate, "val_auc": fit(model, trial, folder, "cuda", train, val)})
    result = pd.DataFrame(trials)
    result.to_csv(REPORTS / f"tuning_{name}.csv", index=False)
    print(result.to_string(index=False), "\nDONE", flush=True)


if __name__ == "__main__":
    main()
