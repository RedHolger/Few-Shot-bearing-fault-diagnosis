"""
Training script for Prototypical Network on CWRU bearing data.
"""

import os
import sys
import yaml
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import mlflow
from tqdm import tqdm, trange

sys.path.insert(0, str(Path(__file__).parent))
from data.fewshot_sampler import FewShotDataset, EpisodicSampler
from models.prototypical_net import PrototypicalNetwork
from utils.metrics import compute_accuracy


def load_configs(config_dir: str = "configs"):
    config_dir = Path(config_dir)
    config = {}
    for fname in ["train.yaml", "model.yaml", "dataset.yaml"]:
        with open(config_dir / fname) as f:
            config.update(yaml.safe_load(f))
    return config


def load_data(cfg):
    windows = np.load(f"data/processed/windows.npy")
    labels = np.load(f"data/processed/labels.npy")
    dataset = FewShotDataset(windows, labels)
    sampler = EpisodicSampler(
        dataset,
        n_way=cfg["n_way"],
        k_shot=cfg["k_shot"],
        k_query=cfg["k_query"],
    )
    return dataset, sampler


def train_epoch(model, sampler, optimizer, device, epoch):
    model.train()
    total_loss = 0
    n_way = sampler.n_way

    pbar = trange(cfg["episodes_per_epoch"], desc=f"Epoch {epoch:3d} Train", leave=False)
    for step in pbar:
        support_x, support_y, query_x, query_y = sampler.sample_episode()
        support_x, support_y = support_x.to(device), support_y.to(device)
        query_x, query_y = query_x.to(device), query_y.to(device)

        prototypes = model.compute_prototypes(support_x, support_y, n_way)
        logits, _ = model.classify(query_x, prototypes)
        loss = model.loss(logits, query_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix(loss=loss.item())

    return total_loss / cfg["episodes_per_epoch"]


@torch.no_grad()
def validate(model, sampler, device, epoch):
    model.eval()
    all_preds, all_targets = [], []
    n_way = sampler.n_way

    pbar = trange(cfg["val_episodes"], desc=f"Epoch {epoch:3d} Val  ", leave=False)
    for _ in pbar:
        support_x, support_y, query_x, query_y = sampler.sample_episode()
        support_x, support_y = support_x.to(device), support_y.to(device)
        query_x, query_y = query_x.to(device), query_y.to(device)

        prototypes = model.compute_prototypes(support_x, support_y, n_way)
        logits, _ = model.classify(query_x, prototypes)
        preds = logits.argmax(dim=1)

        all_preds.append(preds.cpu())
        all_targets.append(query_y.cpu())

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    return compute_accuracy(all_preds, all_targets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg_train = yaml.safe_load(f)
    cfg = load_configs()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    print("Loading data...")
    dataset, sampler = load_data(cfg)
    print(f"Dataset: {len(dataset)} windows, {len(sampler.available_labels)} classes")

    # Model
    model = PrototypicalNetwork(cfg["model"]).to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters")

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg_train["learning_rate"],
        weight_decay=cfg_train["weight_decay"],
    )
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg_train["scheduler"]["step_size"], gamma=cfg_train["scheduler"]["gamma"]
    )

    # Experiment tracking
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(f"experiments/tensorboard/{run_name}") if cfg_train.get("use_tensorboard") else None

    if cfg_train.get("use_mlflow"):
        mlflow.set_experiment(cfg_train.get("experiment_name", "prototypical_cwru"))
        mlflow.start_run(run_name=run_name)
        params = {**cfg_train, **cfg["model"]}
        if isinstance(cfg.get("dataset"), dict):
            params.update(cfg["dataset"])
        else:
            params["dataset"] = cfg.get("dataset", "unknown")
        mlflow.log_params(params)

    # Training loop
    best_val_acc = 0.0
    epoch_bar = trange(1, cfg_train["num_epochs"] + 1, desc="Overall")
    for epoch in epoch_bar:
        train_loss = train_epoch(model, sampler, optimizer, device, epoch)
        val_acc = validate(model, sampler, device, epoch)
        scheduler.step()

        if writer:
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Acc/val", val_acc, epoch)

        if cfg_train.get("use_mlflow"):
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("val_acc", val_acc, step=epoch)

        epoch_bar.set_postfix(loss=f"{train_loss:.4f}", acc=f"{val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "experiments/saved_models/best.pt")

        if epoch % cfg_train["save_interval"] == 0:
            torch.save(
                model.state_dict(), f"experiments/saved_models/epoch_{epoch}.pt"
            )

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")

    if cfg_train.get("use_mlflow"):
        mlflow.log_metric("best_val_acc", best_val_acc)
        mlflow.end_run()
    if writer:
        writer.close()