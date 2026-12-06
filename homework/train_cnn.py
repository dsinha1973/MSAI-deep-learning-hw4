"""
Usage:
    python -m homework.train_cnn
"""

import torch
import torch.nn as nn

from homework.models import CNNPlanner, save_model
from homework.datasets.road_dataset import load_data


def train():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_loader = load_data(
        "drive_data/train",
        transform_pipeline="default",
        batch_size=128,
        shuffle=True,
    )

    val_loader = load_data(
        "drive_data/val",
        transform_pipeline="default",
        batch_size=128,
        shuffle=False,
    )

    model = CNNPlanner().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4,
    )

    loss_fn = nn.SmoothL1Loss(
        reduction="none"
    )

    best_val_loss = float("inf")

    epochs = 40

    for epoch in range(epochs):

        model.train()

        train_loss = 0.0

        for batch in train_loader:

            image = batch["image"].to(device)

            waypoints = batch["waypoints"].to(device)

            waypoint_mask = (
                batch["waypoints_mask"]
                .float()
                .to(device)
            )

            optimizer.zero_grad()

            pred = model(image)

            loss = loss_fn(
                pred,
                waypoints,
            )

            loss = loss.mean(dim=-1)

            loss = (
                loss * waypoint_mask
            ).sum() / waypoint_mask.sum().clamp(min=1)

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for batch in val_loader:

                image = batch["image"].to(device)

                waypoints = batch["waypoints"].to(device)

                waypoint_mask = (
                    batch["waypoints_mask"]
                    .float()
                    .to(device)
                )

                pred = model(image)

                loss = loss_fn(
                    pred,
                    waypoints,
                )

                loss = loss.mean(dim=-1)

                loss = (
                    loss * waypoint_mask
                ).sum() / waypoint_mask.sum().clamp(min=1)

                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(
            f"Epoch {epoch+1:02d}/{epochs} "
            f"train={train_loss:.4f} "
            f"val={val_loss:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            save_model(model)

            print(
                f"Saved model val={val_loss:.4f}"
            )

    print("Training complete")


if __name__ == "__main__":
    train()
