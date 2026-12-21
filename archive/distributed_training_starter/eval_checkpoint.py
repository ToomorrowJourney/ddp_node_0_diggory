"""Evaluate a frozen train_baseline.py checkpoint once on the official held-out test set."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support

from unsw.data import LABELS, load
from unsw.model import model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("archive/distributed_training_starter/outputs/cmp_suite01_r2_stratified/best.pt"),
        help="Path to frozen checkpoint produced by train_baseline.py",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("experiments/web_demo_s42/data.npz"),
        help="Path to prepared data.npz (with labels.json beside it)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write heldout_test.json, test_per_class.csv, test_confusion.csv (default: checkpoint dir)",
    )
    parser.add_argument("--batch-size", type=int, default=4096)
    return parser.parse_args()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_checkpoint(checkpoint_path, data_path, output_dir=None, batch_size=4096):
    checkpoint_path = Path(checkpoint_path)
    data_path = Path(data_path)
    out = Path(output_dir) if output_dir is not None else checkpoint_path.parent
    out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    data = load(data_path)
    if data["labels"] != LABELS:
        raise ValueError("Expected the original UNSW-NB15 ten-class label mapping.")

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    required = {"model_state_dict", "epoch", "input_dim", "labels"}
    missing = required.difference(state.keys())
    if missing:
        raise ValueError(f"Checkpoint missing required keys: {sorted(missing)}")
    if state["labels"] != data["labels"]:
        raise ValueError("Checkpoint labels differ from prepared dataset labels.")

    x_test = torch.from_numpy(data["X_test"]).float()
    y_test = torch.from_numpy(data["y_test"]).long()
    y_train = torch.from_numpy(data["y_train"]).long()
    if x_test.shape[1] != state["input_dim"]:
        raise ValueError(
            f"Feature width mismatch: checkpoint={state['input_dim']}, data={x_test.shape[1]}"
        )

    names = sorted(LABELS, key=LABELS.get)
    k = len(names)
    train_counts = torch.bincount(y_train, minlength=k).numpy()

    net = model(state["input_dim"], n_classes=k)
    net.load_state_dict(state["model_state_dict"])
    net.eval()

    started = time.perf_counter()
    matrix = torch.zeros(k * k, dtype=torch.long)
    with torch.inference_mode():
        for features, labels in zip(x_test.split(batch_size), y_test.split(batch_size)):
            predicted = net(features).argmax(1)
            matrix += torch.bincount(k * labels + predicted, minlength=k * k)
    elapsed_s = time.perf_counter() - started

    matrix_np = matrix.numpy().reshape(k, k)
    truth, predicted = np.indices(matrix_np.shape)
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth.ravel(),
        predicted.ravel(),
        sample_weight=matrix_np.ravel(),
        labels=range(k),
        zero_division=0,
    )
    support = matrix_np.sum(axis=1)
    per_class = {}
    for i, name in enumerate(names):
        other = matrix_np[i].copy()
        other[i] = 0
        per_class[name] = {
            "train_support": int(train_counts[i]),
            "support": int(support[i]),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "false_negatives": int(support[i] - matrix_np[i, i]),
            "false_positives": int(matrix_np[:, i].sum() - matrix_np[i, i]),
            "most_common_wrong_prediction": names[other.argmax()] if other.any() else None,
        }

    rare = train_counts < 2000
    digest = hashlib.sha256("\n".join(data.get("test_ids", [])).encode()).hexdigest()[:16]
    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(state["epoch"]),
        "data": str(data_path),
        "test_ids_sha": digest,
        "test_samples": int(len(y_test)),
        "test_seconds": float(elapsed_s),
        "accuracy": float(matrix_np.trace() / matrix_np.sum()),
        "macro_f1": float(f1.mean()),
        "rare_macro_f1": float(f1[rare].mean()) if rare.any() else None,
        "per_class": per_class,
        "confusion_matrix": matrix_np.tolist(),
    }

    (out / "heldout_test.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_csv(
        out / "test_per_class.csv",
        [{"class": name, **row} for name, row in per_class.items()],
    )
    write_csv(
        out / "test_confusion.csv",
        [
            {"true/predicted": name, **dict(zip(names, row))}
            for name, row in zip(names, report["confusion_matrix"])
        ],
    )
    return report


def main():
    args = parse_args()
    report = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        data_path=args.data,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )
    print(
        f"Evaluated {report['checkpoint']} (epoch {report['checkpoint_epoch']}) on "
        f"{report['test_samples']} test samples in {report['test_seconds']:.2f}s"
    )
    print(
        f"accuracy={report['accuracy']:.5f} macro_f1={report['macro_f1']:.5f} "
        f"rare_macro_f1={report['rare_macro_f1']:.5f}"
    )


if __name__ == "__main__":
    main()
