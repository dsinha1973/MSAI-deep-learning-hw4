"""
Usage:
    python -m homework.train_cnn
"""

import torch
import torch.nn as nn

from homework.models import CNNPlanner, save_model
from homework.datasets.road_dataset import load_data


def evaluate(model, loader, loss_fn, device):

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for batch in loader:

            image = batch["image"].to(device)

            waypoints = batch["waypoints"].to(device)

            waypoint_mask = (
                batch["waypoints_mask"]
                .float()
                .to(device)
            )

            prediction = model(image)

            loss = loss_fn(
                prediction,
                waypoints,
            )

            loss = loss.mean(dim=-1)

            loss = (
                loss * waypoint_mask
            ).sum() / waypoint_mask.sum().clamp(min=1)

            total_loss += loss.item()

    return total_loss / len(loader)


def train():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    train_loader = load_data(
        "drive_data/train",
        transform_pipeline="default",
        batch_size=128,
        shuffle=True,
        num_workers=2,
    )

    val_loader = load_data(
        "drive_data/val",
        transform_pipeline="default",
        batch_size=128,
        shuffle=False,
        num_workers=2,
    )

    model = CNNPlanner().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=3e-4,
    )

    loss_fn = nn.SmoothL1Loss(
        reduction="none"
    )

    epochs = 30

    best_val_loss = float("inf")

    for epoch in range(epochs):

        model.train()

        running_loss = 0.0

        for batch in train_loader:

            image = batch["image"].to(device)

            waypoints = batch["waypoints"].to(device)

            waypoint_mask = (
                batch["waypoints_mask"]
                .float()
                .to(device)
            )

            optimizer.zero_grad()

            prediction = model(image)

            loss = loss_fn(
                prediction,
                waypoints,
            )

            loss = loss.mean(dim=-1)

            loss = (
                loss * waypoint_mask
            ).sum() / waypoint_mask.sum().clamp(min=1)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)

        val_loss = evaluate(
            model,
            val_loader,
            loss_fn,
            device,
        )

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"train={train_loss:.4f} | "
            f"val={val_loss:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            save_model(model)

            print(
                f"Saved best model "
                f"(val={val_loss:.4f})"
            )

    print("Training complete")


if __name__ == "__main__":
    train()
