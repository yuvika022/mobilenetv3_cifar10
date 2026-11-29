"""Training and evaluation matrix for CompactMobileNetV3 on CIFAR-10."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from model import CompactMobileNetV3, summarize_model

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

EXPERIMENTS = [
    ("sgd_nomom", "SGD (momentum=0.0)", 1e-3, "1e-3"),
    ("sgd_nomom", "SGD (momentum=0.0)", 1e-5, "1e-5"),
    ("sgd_mom", "SGD (momentum=0.9)", 1e-3, "1e-3"),
    ("sgd_mom", "SGD (momentum=0.9)", 1e-5, "1e-5"),
    ("adam", "Adam", 1e-3, "1e-3"),
    ("adam", "Adam", 1e-5, "1e-5"),
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def locate_and_extract_dataset(project_dir: Path) -> Tuple[Path, Path]:
    """Locate cifar10 directory or extract cifar10.zip cleanly, returning (train_dir, test_dir)."""
    cifar_dir = project_dir / "cifar10"
    zip_path = project_dir / "cifar10.zip"

    if not cifar_dir.exists():
        if not zip_path.exists():
            raise FileNotFoundError(
                f"Neither {cifar_dir} nor {zip_path} found in {project_dir}"
            )
        print(f"Extracting {zip_path} to {project_dir}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(project_dir)

    train_dir = cifar_dir / "train"
    if not train_dir.exists():
        train_dir = cifar_dir / "training"
    test_dir = cifar_dir / "test"

    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            f"Expected train/training and test directories inside {cifar_dir}"
        )
    return train_dir, test_dir


class CachedImageFolder(Dataset):
    """Wraps a torchvision.datasets.ImageFolder and caches decoded images in RAM."""

    def __init__(self, folder: datasets.ImageFolder, transform=None) -> None:
        self.classes = folder.classes
        self.transform = transform
        self.samples: List[Tuple[object, int]] = []
        for path, target in folder.samples:
            self.samples.append((folder.loader(path), target))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img, target = self.samples[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, target


def build_dataloaders(
    train_dir: Path,
    test_dir: Path,
    batch_size: int = 128,
    num_workers: int = 0,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    raw_train = datasets.ImageFolder(root=str(train_dir))
    raw_test = datasets.ImageFolder(root=str(test_dir))
    train_dataset = CachedImageFolder(raw_train, transform=train_transform)
    test_dataset = CachedImageFolder(raw_test, transform=test_transform)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        generator=generator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    return train_loader, test_loader, train_dataset.classes


def build_optimizer(
    opt_key: str, model: nn.Module, lr: float
) -> torch.optim.Optimizer:
    if opt_key == "sgd_nomom":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0)
    if opt_key == "sgd_mom":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    if opt_key == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    raise ValueError(f"Unknown optimizer key: {opt_key}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return running_loss / total, 100.0 * correct / total


def run_experiment(
    opt_key: str,
    opt_label: str,
    lr: float,
    lr_tag: str,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    train_loader: DataLoader,
    test_loader: DataLoader,
    output_dir: Path,
    num_classes: int,
) -> Dict:
    csv_path = output_dir / f"results_{opt_key}_lr{lr_tag}.csv"
    ckpt_path = output_dir / f"best_{opt_key}_lr{lr_tag}.pt"

    if csv_path.exists():
        print(f"[SKIP] {csv_path.name} already exists.")
        with open(csv_path, "r", newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            best_row = max(rows, key=lambda r: float(r["test_acc"]))
            last_row = rows[-1]
            total_time = sum(float(r.get("epoch_time_sec", 0.0)) for r in rows)
            return {
                "opt_key": opt_key,
                "opt_label": opt_label,
                "lr": lr,
                "lr_tag": lr_tag,
                "epochs": len(rows),
                "final_train_acc": float(last_row["train_acc"]),
                "final_test_acc": float(last_row["test_acc"]),
                "best_test_acc": float(best_row["test_acc"]),
                "final_test_loss": float(last_row["test_loss"]),
                "training_time_sec": total_time,
                "csv_path": str(csv_path),
            }

    print(f"\n{'=' * 70}")
    print(f"Starting Run: {opt_label} | lr={lr_tag} | epochs={epochs} | device={device}")
    print(f"{'=' * 70}")

    set_seed(seed)
    model = CompactMobileNetV3(num_classes=num_classes).to(device)
    optimizer = build_optimizer(opt_key, model, lr)
    criterion = nn.CrossEntropyLoss()

    best_test_acc = -1.0
    best_state = None
    history = []
    run_start = time.time()

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        ep_time = time.time() - ep_start

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append(
            {
                "epoch": epoch,
                "train_loss": f"{train_loss:.6f}",
                "train_acc": f"{train_acc:.4f}",
                "test_loss": f"{test_loss:.6f}",
                "test_acc": f"{test_acc:.4f}",
                "epoch_time_sec": f"{ep_time:.2f}",
            }
        )

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"[{opt_key} lr={lr_tag}] Epoch {epoch:3d}/{epochs:3d} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:6.2f}% | "
                f"Test Loss: {test_loss:.4f} Acc: {test_acc:6.2f}% | "
                f"Best: {best_test_acc:6.2f}% ({ep_time:.1f}s)"
            )

    total_time = time.time() - run_start

    # Save best model weights immediately after run finishes
    if best_state is not None:
        torch.save(best_state, ckpt_path)

    # Save epoch-by-epoch CSV atomically
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with open(tmp_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_acc",
                "test_loss",
                "test_acc",
                "epoch_time_sec",
            ],
        )
        writer.writeheader()
        writer.writerows(history)
    os.replace(tmp_csv, csv_path)

    last_row = history[-1]
    print(
        f"Finished {opt_label} lr={lr_tag} in {total_time:.1f}s | "
        f"Best Test Acc: {best_test_acc:.2f}% | Saved: {csv_path.name}"
    )

    return {
        "opt_key": opt_key,
        "opt_label": opt_label,
        "lr": lr,
        "lr_tag": lr_tag,
        "epochs": epochs,
        "final_train_acc": float(last_row["train_acc"]),
        "final_test_acc": float(last_row["test_acc"]),
        "best_test_acc": best_test_acc,
        "final_test_loss": float(last_row["test_loss"]),
        "training_time_sec": total_time,
        "csv_path": str(csv_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train CompactMobileNetV3 on CIFAR-10 across 6 optimizer/LR setups."
    )
    parser.add_argument("--epochs", type=int, default=150, help="Number of epochs per run")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Project root directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for CSVs, checkpoints, plots, and summary",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or (args.project_dir / "outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")

    train_dir, test_dir = locate_and_extract_dataset(args.project_dir)
    train_loader, test_loader, classes = build_dataloaders(
        train_dir, test_dir, batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed
    )
    print(
        f"Loaded CIFAR-10 ({len(classes)} classes): "
        f"{len(train_loader.dataset)} train, {len(test_loader.dataset)} test images"
    )

    set_seed(args.seed)
    summary_model = CompactMobileNetV3(num_classes=len(classes))
    total_params, total_macs = summarize_model(summary_model, print_summary=True)

    run_summaries = []
    for opt_key, opt_label, lr, lr_tag in EXPERIMENTS:
        summary = run_experiment(
            opt_key=opt_key,
            opt_label=opt_label,
            lr=lr,
            lr_tag=lr_tag,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
            train_loader=train_loader,
            test_loader=test_loader,
            output_dir=output_dir,
            num_classes=len(classes),
        )
        run_summaries.append(summary)

    meta = {
        "device": str(device),
        "batch_size": args.batch_size,
        "seed": args.seed,
        "epochs": args.epochs,
        "total_params": total_params,
        "total_macs": total_macs,
        "classes": classes,
        "runs": run_summaries,
    }
    with open(output_dir / "experiment_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nAll experiments complete. Metadata saved to {output_dir / 'experiment_metadata.json'}")


if __name__ == "__main__":
    main()
