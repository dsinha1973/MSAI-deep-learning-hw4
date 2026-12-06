"""
Usage:
    python3 -m homework.train_planner
"""

import torch
import torch.nn as nn

from homework.models import MLPPlanner, save_model
from homework.datasets.road_dataset import load_data


def train():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    train_loader = load_data(
        "drive_data/train",
        transform_pipeline="state_only",
        batch_size=128,
        shuffle=True,
    )

    val_loader = load_data(
        "drive_data/val",
        transform_pipeline="state_only",
        batch_size=128,
        shuffle=False,
    )

    model = MLPPlanner().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    loss_fn = nn.SmoothL1Loss(reduction="none")

    best_val_loss = float("inf")
    num_epochs = 30

    for epoch in range(num_epochs):

        model.train()
        train_loss = 0.0

        for batch in train_loader:

            track_left = batch["track_left"].to(device)
            track_right = batch["track_right"].to(device)
            waypoints = batch["waypoints"].to(device)
            waypoints_mask = batch["waypoints_mask"].float().to(device)

            optimizer.zero_grad()

            pred = model(
                track_left=track_left,
                track_right=track_right,
            )

            loss = loss_fn(pred, waypoints)

            loss = loss.mean(dim=-1)

            loss = (
                loss * waypoints_mask
            ).sum() / waypoints_mask.sum().clamp(min=1)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():

            for batch in val_loader:

                track_left = batch["track_left"].to(device)
                track_right = batch["track_right"].to(device)
                waypoints = batch["waypoints"].to(device)
                waypoints_mask = batch["waypoints_mask"].float().to(device)

                pred = model(
                    track_left=track_left,
                    track_right=track_right,
                )

                loss = loss_fn(pred, waypoints)

                loss = loss.mean(dim=-1)

                loss = (
                    loss * waypoints_mask
                ).sum() / waypoints_mask.sum().clamp(min=1)

                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(
            f"Epoch {epoch+1:02d}/{num_epochs} "
            f"train={train_loss:.4f} "
            f"val={val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            save_model(model)

            print(
                f"Saved model "
                f"(val={val_loss:.4f})"
            )

    print("Training complete")


if __name__ == "__main__":
    train()

