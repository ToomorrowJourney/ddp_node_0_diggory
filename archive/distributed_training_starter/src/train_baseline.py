"""Train the repository's multiclass MLP on a prepared UNSW-NB15 split."""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.nn.functional import cross_entropy

from unsw.data import LABELS, class_weights, load
from unsw.model import model
from .distributed import barrier, cleanup_distributed, reduce_sum, setup_distributed, wrap_ddp
from .logger import setup_logger


BASELINE_SPLITS = {
    42: (1779331, 253637, 507079, "9d6f04c123a6ca10"),
    43: (1778175, 252723, 509149, "0e7da2dbd50ed912"),
    44: (1780056, 254197, 505794, "82955f63607dc8cd"),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, choices=BASELINE_SPLITS, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=4096)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--sampling", choices=("shuffle", "stratified"), default="shuffle",
                        help="Global batch order. Stratified spreads each class across the epoch.")
    parser.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--sync-interval", type=int, default=1,
                        help="1 uses DDP gradient sync; larger values use periodic Local SGD model averaging.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--test", action="store_true", help="Score the frozen checkpoint on test")
    parser.add_argument("--allow-other-split", action="store_true", help="Permit an explicitly labeled alternate split")
    args = parser.parse_args()
    if min(args.epochs, args.global_batch_size, args.eval_batch_size, args.sync_interval) < 1 or not 0 <= args.alpha <= 1:
        parser.error("Epochs, batch sizes and sync interval must be positive, and alpha must be in [0, 1].")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive.")
    if args.sync_interval > 1 and args.optimizer != "sgd":
        parser.error("Periodic model averaging requires --optimizer sgd.")
    return args


def load_split(args):
    data = load(args.data)
    if data["labels"] != LABELS:
        raise ValueError("Expected the original UNSW-NB15 ten-class label mapping.")
    names = sorted(LABELS, key=LABELS.get)
    splits = {
        name: (torch.from_numpy(data[f"X_{name}"]).float(), torch.from_numpy(data[f"y_{name}"]).long())
        for name in ("train", "val", "test")
    }
    dim = splits["train"][0].shape[1]
    for name, (x, y) in splits.items():
        if not len(y) or x.shape != (len(y), dim):
            raise ValueError(f"Invalid feature and label shapes in {name}.")
    counts = tuple(len(y) for _, y in splits.values())
    digest = hashlib.sha256("\n".join(data.get("test_ids", [])).encode()).hexdigest()[:16]
    audit_path = args.data.with_name("audit.json")
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    expected_features = {"byte_ratio", "pkt_ratio", "mean_ratio", "payload_est", "load_ratio",
                         "jit_ratio", "intpkt_ratio", "srv_src_share", "srv_dst_share"}
    baseline = (
        (*counts, digest) == BASELINE_SPLITS[args.seed]
        and dim == 208
        and audit.get("source") == "raw"
        and audit.get("seed") == args.seed
        and audit.get("shared_feature_vectors_between_splits") == 0
        and set(audit.get("dropped_features", [])) == {"sttl", "dttl", "ct_state_ttl"}
        and set(audit.get("derived_features", [])) == expected_features
    )
    if not baseline and not args.allow_other_split:
        raise ValueError("Data does not match the finalized baseline. Prepare it using baseline.md §5.1.")
    return splits, names, baseline, digest


def epoch_order(y, seed, sampling):
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(y), generator=generator)
    if sampling == "shuffle":
        return order
    labels = y[order]
    positions = torch.empty(len(y), dtype=torch.float64)
    for label in labels.unique():
        indices = (labels == label).nonzero(as_tuple=True)[0]
        offset = torch.rand((), generator=generator, dtype=torch.float64)
        positions[indices] = (torch.arange(len(indices), dtype=torch.float64) + offset) / len(indices)
    return order[positions.argsort(stable=True)]


def train_epoch(net, optimizer, train, weights, args, info, epoch):
    x, y = train
    rank, world, device = info["rank"], info["world_size"], info["device"]
    local_sgd = args.sync_interval > 1
    net.train()
    batches = list(epoch_order(y, args.seed + epoch, args.sampling).split(args.global_batch_size))
    if len(batches[-1]) < world:
        tail = batches.pop()
        batches[-1] = torch.cat((batches[-1], tail))
    example_weights = weights[y]
    weight_sums = torch.stack([example_weights[batch].sum() for batch in batches]).to(device)
    device_weights = weights.to(device)
    totals = torch.zeros(2, device=device)
    for index, batch in enumerate(batches):
        local = batch[rank::world]
        features, labels = x[local].to(device), y[local].to(device)
        optimizer.zero_grad(set_to_none=True)
        with net.no_sync() if local_sgd else nullcontext():
            logits = net(features)
            loss_sum = cross_entropy(logits, labels, weight=device_weights, reduction="sum")
            # Averaged gradients match the weighted mean over the global batch.
            (loss_sum * world / weight_sums[index]).backward()
        optimizer.step()
        if local_sgd and ((index + 1) % args.sync_interval == 0 or index + 1 == len(batches)):
            with torch.no_grad():
                flat = torch.nn.utils.parameters_to_vector(net.parameters())
                reduce_sum(flat, True)
                for parameter, average in zip(net.parameters(), flat.div_(world).split(
                    [p.numel() for p in net.parameters()]
                )):
                    parameter.copy_(average.view_as(parameter))
        totals[0] += loss_sum.detach()
        totals[1] += (logits.argmax(1) == labels).sum()
    reduce_sum(totals, info["distributed"])
    return totals[0].item() / example_weights.sum().item(), totals[1].item() / len(y)


@torch.inference_mode()
def evaluate(net, split, names, info, batch_size, train_counts):
    rank, world, device = info["rank"], info["world_size"], info["device"]
    x, y = split
    k = len(names)
    net.eval()
    matrix = torch.zeros(k * k, dtype=torch.long, device=device)
    for features, labels in zip(x[rank::world].split(batch_size), y[rank::world].split(batch_size)):
        predicted = net(features.to(device)).argmax(1)
        matrix += torch.bincount(k * labels.to(device) + predicted, minlength=k * k)
    reduce_sum(matrix, info["distributed"])
    matrix = matrix.cpu().numpy().reshape(k, k)
    truth, predicted = np.indices(matrix.shape)
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth.ravel(), predicted.ravel(), sample_weight=matrix.ravel(), labels=range(k), zero_division=0
    )
    support = matrix.sum(axis=1)
    per_class = {}
    for i, name in enumerate(names):
        other = matrix[i].copy()
        other[i] = 0
        per_class[name] = {
            "train_support": int(train_counts[i]), "support": int(support[i]),
            "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
            "false_negatives": int(support[i] - matrix[i, i]),
            "false_positives": int(matrix[:, i].sum() - matrix[i, i]),
            "most_common_wrong_prediction": names[other.argmax()] if other.any() else None,
        }
    rare = train_counts < 2000
    return {
        "accuracy": float(matrix.trace() / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "rare_macro_f1": float(f1[rare].mean()) if rare.any() else None,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args, info):
    rank, world, device = info["rank"], info["world_size"], info["device"]
    main = rank == 0
    started = time.perf_counter()
    splits, names, baseline, digest = load_split(args)
    x_train, y_train = splits["train"]
    if world > min(args.global_batch_size, len(y_train)):
        raise ValueError("Every rank must have at least one sample per training step.")
    if args.sync_interval > 1 and world < 2:
        raise ValueError("Periodic model averaging requires at least two ranks.")
    counts = torch.bincount(y_train, minlength=len(names)).numpy()
    weights = torch.tensor(class_weights(y_train.numpy(), len(names), args.alpha), dtype=torch.float32)
    torch.manual_seed(args.seed)
    raw_net = model(x_train.shape[1], n_classes=len(names)).to(device)
    net = wrap_ddp(raw_net, device, info["distributed"], info["local_rank"])
    optimizer_type = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[args.optimizer]
    optimizer = optimizer_type(net.parameters(), lr=args.lr)
    out = args.output
    checkpoint = out / "best.pt"
    barrier(info["distributed"])
    if main:
        out.mkdir(parents=True, exist_ok=False)
        logger = setup_logger(name="UNSW-DDP", log_dir=str(out), log_filename="training.log")
        logger.info("Split=%s data=%s seed=%d test_ids_sha=%s rows=%s features=%d",
                    "finalized_baseline" if baseline else "alternate", args.data, args.seed, digest,
                    {name: len(y) for name, (_, y) in splits.items()}, x_train.shape[1])
        logger.info("Technique: baseline MLP 512-256-128-64, %s lr=%g, weighted cross entropy "
                    "alpha=%.3f, global batches (%s) with disjoint rank slices, exact unpadded "
                    "evaluation, validation macro-F1 checkpoint selection, rare train support <2000",
                    args.optimizer, args.lr, args.alpha, args.sampling)
        logger.info("Update: %s, sync interval=%d",
                    "Local SGD parameter averaging" if args.sync_interval > 1 else "DDP gradient all-reduce",
                    args.sync_interval)
        logger.info("World size=%d device=%s backend=%s global batch=%d train support=%s",
                    world, device, torch.distributed.get_backend() if world > 1 else "single process",
                    args.global_batch_size, dict(zip(names, counts.tolist())))
    barrier(info["distributed"])
    trained_at = time.perf_counter()
    best_score = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        loss, accuracy = train_epoch(net, optimizer, splits["train"], weights, args, info, epoch)
        train_seconds = time.perf_counter() - epoch_start
        val = evaluate(raw_net, splits["val"], names, info, args.eval_batch_size, counts)
        eval_seconds = time.perf_counter() - epoch_start - train_seconds
        if val["macro_f1"] > best_score:
            best_score, best_epoch, best_val = val["macro_f1"], epoch, val
            if main:
                torch.save({"model_state_dict": raw_net.state_dict(), "epoch": epoch,
                            "input_dim": x_train.shape[1], "labels": LABELS}, checkpoint)
        history.append(dict(epoch=epoch, train_loss=loss, train_accuracy=accuracy,
                            val_accuracy=val["accuracy"], val_macro_f1=val["macro_f1"],
                            val_rare_macro_f1=val["rare_macro_f1"], train_seconds=train_seconds,
                            validation_seconds=eval_seconds, rows_per_second=len(y_train) / train_seconds))
        if main:
            logger.info("Epoch %d/%d %s", epoch, args.epochs, history[-1])
            with (out / "validation_classes.jsonl").open("a") as stream:
                stream.write(json.dumps({"epoch": epoch, "per_class": val["per_class"]}) + "\n")
    barrier(info["distributed"])
    training_wall = time.perf_counter() - trained_at
    results = {"config": {**vars(args), "data": str(args.data), "output": str(out)},
               "baseline_split": baseline, "test_ids_sha": digest, "world_size": world,
               "device": str(device), "torch_version": torch.__version__, "best_epoch": best_epoch,
               "validation": best_val, "setup_seconds": trained_at - started,
               "training_wall_seconds": training_wall}
    if args.test:
        test_start = time.perf_counter()
        if main:
            state = torch.load(checkpoint, map_location=device, weights_only=True)
            raw_net.load_state_dict(state["model_state_dict"])
        if info["distributed"]:
            for parameter in raw_net.parameters():
                torch.distributed.broadcast(parameter.detach(), src=0)
        results["test"] = evaluate(raw_net, splits["test"], names, info, args.eval_batch_size, counts)
        results["test_seconds"] = time.perf_counter() - test_start
    if main:
        write_csv(out / "history.csv", history)
        for split in ("validation", "test"):
            if split in results:
                report = results[split]
                write_csv(out / f"{split}_per_class.csv",
                          [{"class": name, **row} for name, row in report["per_class"].items()])
                write_csv(out / f"{split}_confusion.csv",
                          [{"true/predicted": name, **dict(zip(names, row))}
                           for name, row in zip(names, report["confusion_matrix"])])
                logger.info("%s accuracy=%.5f macro-F1=%.5f rare macro-F1=%s", split,
                            report["accuracy"], report["macro_f1"], report["rare_macro_f1"])
                for name, row in report["per_class"].items():
                    if row["train_support"] < 2000:
                        logger.info("%s rare class %s %s", split, name, row)
        (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        logger.info("Best epoch=%d setup=%.2fs training wall=%.2fs test_seconds=%s",
                    best_epoch, results["setup_seconds"], training_wall, results.get("test_seconds"))


def main():
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a new run output directory: {args.output}")
    info = setup_distributed(args.device)
    try:
        run(args, info)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
