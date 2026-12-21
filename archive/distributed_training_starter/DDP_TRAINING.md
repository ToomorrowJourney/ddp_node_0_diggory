# UNSW-NB15 multiclass DDP training

Run from the repository root with PyTorch, NumPy, pandas, joblib and scikit-learn installed. Use the raw grouped 70/10/20 split documented in [baseline.md](../../baseline.md). Prepare seeds 42, 43 and 44 with baseline section 5.1. The trainer checks the dataset audit, class mapping, feature width, partition sizes and documented test-ID fingerprint. It uses the prepared arrays and train-only preprocessing as supplied.

## Training technique

- The network and Adam learning rate are inherited from the centralized `torch_mlp` baseline. Default training lasts 30 epochs with a **global** batch of 256. PyTorch uses NCCL on CUDA and Gloo on CPU.
- Every epoch uses one deterministic permutation of the training split. Ranks process disjoint slices of each global batch and synchronize gradients before each optimizer update. A final batch smaller than the number of ranks is folded into the preceding batch so that every training row contributes exactly once. The weighted cross-entropy denominator covers the entire global batch, including an uneven final batch. Each process keeps a host copy of the prepared features and transfers its own batches to its device.
- Start with the baseline's class weighting, α = 0.25. Try α = 0.50 and 0.75 for additional minority-class emphasis. Higher α increases the contribution of rare examples and can trade precision or overall accuracy for recall. Validation macro-F1 selects each run's checkpoint. Compare the candidates on validation macro-F1, accuracy, and precision and recall for classes with fewer than 2,000 training rows before freezing α.
- Validation and test rows are partitioned without padding. The summed confusion matrix records per-class support, precision, recall, F1, false positives, false negatives, and the most frequent wrong prediction. For rare classes, read the counts alongside the rates.
- `history.csv` records training and validation times separately and reports global training rows per second. `results.json` records setup, synchronized training wall time, and optional test time. Run the same α, seed, epoch count, and batch size with one and multiple ranks on the same host to isolate speed. With CPU, compare at a fixed total thread budget when assessing scaling.

## Commands

```bash
module=archive.distributed_training_starter.src.train_baseline
root=archive/distributed_training_starter/outputs
for seed in 42 43 44; do
  data=experiments/data_s${seed}/data.npz
  torchrun --standalone --nproc-per-node=1 -m "$module" \
    --data "$data" --seed "$seed" --alpha 0.25 --output "$root/s${seed}_r1_a025"
  for alpha in 0.25 0.50 0.75; do
    torchrun --standalone --nproc-per-node=2 -m "$module" \
      --data "$data" --seed "$seed" --alpha "$alpha" --output "$root/s${seed}_r2_a${alpha}"
  done
done
```

After selecting α from the validation runs, repeat the chosen configuration with `--test` and a fresh output directory. Compare against the same split's centralized MLP and XGBoost E8. Report the mean across seeds and the per-seed rare-class support and errors. Each output directory contains `training.log`, `history.csv`, `validation_classes.jsonl`, a checkpoint, a JSON summary and confusion and per-class CSVs.

## Two machines

Use the same repository revision, dependencies, prepared `data.npz`, `audit.json` and `labels.json` on both nodes. Set `MASTER_PRIVATE_IP` to the rank-0 node's private IP reachable by rank 1. Allow the PyTorch rendezvous port and backend peer traffic between the nodes on the private network. The SSH jump host is only for remote command access.

For the requested run, set `MASTER_PRIVATE_IP=172.31.31.153` on both hosts. Use `NODE_RANK=0` on the current workspace host and `NODE_RANK=1` on `ddp-node-1` (`172.31.27.44`).

```bash
NODE_RANK=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

python3 -m torch.distributed.run \
--nnodes=2 --nproc-per-node=1 --node-rank="$NODE_RANK" \
--master-addr=172.31.31.153 --master-port=29500 \
-m archive.distributed_training_starter.src.train_baseline \
--data tmp/unsw-ddp-official/data.npz --seed 42 --alpha 0.25 --epochs 8 \
--output archive/distributed_training_starter/outputs/two_nodes_s42_a025
```

Rank 0 writes the run directory. Rank 1 participates in training and evaluation and receives the best checkpoint parameters by broadcast for the optional final test.

The [benchmark log](DDP_BENCHMARK.log) documents the run performed in this workspace.
