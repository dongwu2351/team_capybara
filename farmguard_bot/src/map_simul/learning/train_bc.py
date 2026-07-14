from __future__ import annotations

from pathlib import Path
import argparse
import json
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from learning.config import LearningConfig, OBSERVATION_FIELDS
from learning.data.dataset_loader import FrameDataset, create_episode_split, load_frames
from learning.models import HerdingMLPPolicy
from learning.normalization import NormalizationStats


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def action_loss(prediction: torch.Tensor, target: torch.Tensor, huber: nn.Module):
    translation = huber(prediction[:, :2], target[:, :2])
    rotation = huber(prediction[:, 2], target[:, 2])
    return translation + 0.5 * rotation, translation, rotation


def train(
    dataset_dir: Path, output: Path, epochs: int, batch_size: int,
    learning_rate: float, seed: int,
) -> dict:
    seed_all(seed); output.mkdir(parents=True, exist_ok=True)
    # Keep the manifest inside this run so a fresh run can never silently reuse
    # a split created for an older dataset with matching episode filenames.
    split_path = output / "episode_split.json"
    split = create_episode_split(dataset_dir, split_path, seed)
    train_x, train_y = load_frames(dataset_dir, split["train"])
    val_x, val_y = load_frames(dataset_dir, split["validation"])
    test_x, test_y = load_frames(dataset_dir, split["test"])
    stats = NormalizationStats.fit(train_x); stats.save(output / "normalization.json")
    train_x, val_x, test_x = map(stats.normalize, (train_x, val_x, test_x))
    train_loader = DataLoader(FrameDataset(train_x, train_y), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(FrameDataset(val_x, val_y), batch_size=batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HerdingMLPPolicy(train_x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
    huber = nn.HuberLoss(); history = []; best = float("inf"); stale = 0
    for epoch in range(1, epochs + 1):
        model.train(); totals = np.zeros(3); batches = 0
        for obs, action in train_loader:
            obs, action = obs.to(device), action.to(device)
            optimizer.zero_grad(); losses = action_loss(model(obs), action, huber)
            losses[0].backward(); optimizer.step()
            totals += [float(item.detach()) for item in losses]; batches += 1
        model.eval(); validation = 0.0
        with torch.no_grad():
            for obs, action in val_loader:
                validation += float(action_loss(model(obs.to(device)), action.to(device), huber)[0])
        validation /= max(1, len(val_loader)); scheduler.step(validation)
        row = {"epoch": epoch, "loss": totals[0]/batches, "translation_loss": totals[1]/batches,
               "rotation_loss": totals[2]/batches, "validation_loss": validation,
               "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row); print(json.dumps(row))
        checkpoint = {"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                      "observation_dim": train_x.shape[1], "observation_fields": OBSERVATION_FIELDS,
                      "corner_strategy": "measured_70cm_hysteresis_85cm",
                      "epoch": epoch, "seed": seed}
        torch.save(checkpoint, output / "last_model.pt")
        if validation < best:
            best = validation; stale = 0; torch.save(checkpoint, output / "best_model.pt")
        else:
            stale += 1
            if stale >= 15: break
    best_model = torch.load(output / "best_model.pt", map_location=device)
    model.load_state_dict(best_model["model_state"]); model.eval()
    with torch.no_grad(): prediction = model(torch.from_numpy(test_x).to(device)).cpu().numpy()
    metrics = {"test_mae": float(np.mean(np.abs(prediction-test_y))),
               "test_rmse": float(np.sqrt(np.mean((prediction-test_y)**2))),
               "best_validation_loss": best, "seed": seed}
    (output / "training_history.json").write_text(json.dumps({"history": history, "metrics": metrics}, indent=2), encoding="utf-8")
    (output / "model_config.json").write_text(json.dumps({"observation_dim": train_x.shape[1], "observation_fields": OBSERVATION_FIELDS, "corner_strategy": "measured_70cm_hysteresis_85cm", "architecture": [128,128,64,3]}, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(); ax.plot([r["loss"] for r in history], label="train"); ax.plot([r["validation_loss"] for r in history], label="validation"); ax.legend(); ax.set_xlabel("epoch"); ax.set_ylabel("Huber loss"); fig.savefig(output / "loss_curve.png", dpi=160); plt.close(fig)
    return metrics


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--dataset",type=Path,default=Path("datasets/expert")); parser.add_argument("--output",type=Path,default=Path("models/behavior_cloning")); parser.add_argument("--epochs",type=int,default=100); parser.add_argument("--batch-size",type=int,default=256); parser.add_argument("--learning-rate",type=float,default=3e-4); parser.add_argument("--seed",type=int,default=20260710); args=parser.parse_args()
    print(json.dumps(train(args.dataset,args.output,args.epochs,args.batch_size,args.learning_rate,args.seed),indent=2))


if __name__ == "__main__": main()
