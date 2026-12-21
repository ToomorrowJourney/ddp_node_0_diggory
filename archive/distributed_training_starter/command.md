# Lệnh chạy DDP trên hai máy

- **Rank 0** — `172.31.31.153`, máy đang có repo và dữ liệu benchmark.
- **Rank 1** — `172.31.27.44`, máy đã nhận bản sao repo.

## 1. Kiểm tra PyTorch trên từng máy

Trên **rank 0**, thử môi trường đã dùng cho benchmark:

```bash
/tmp/unsw-ddp-venv/bin/python3 -c 'import torch; print(torch.__version__)'
```

Trên **rank 1**, và trên rank 0 nếu lệnh trên thất bại, chạy khối sau để cài trong thư mục repo. Khối lệnh này dùng tài khoản hiện tại, không cần `sudo`.

```bash
cd ~/cyberattack_detection
python3 -m venv --without-pip .venv-ddp &&
  curl -fL https://bootstrap.pypa.io/get-pip.py -o /tmp/unsw-ddp-get-pip.py &&
  .venv-ddp/bin/python /tmp/unsw-ddp-get-pip.py &&
  .venv-ddp/bin/python -m pip install numpy pandas scikit-learn joblib &&
  .venv-ddp/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu &&
  .venv-ddp/bin/python -c 'import torch; print(torch.__version__)'
```

## 2. Đồng bộ dữ liệu từ rank 0

Chạy trên **rank 0**. Bước này copy bộ CSV đã tiền xử lý dùng cho benchmark thử trên hai máy.

```bash
ls -lh /tmp/unsw-ddp-official/{data.npz,labels.json,audit.json}
rsync -aP -e 'ssh -i ~/.ssh/ddp_sync_ed25519 -o IdentitiesOnly=yes' \
/tmp/unsw-ddp-official/ \
ddp-canh@172.31.27.44:/tmp/unsw-ddp-official/
```

Nếu thư mục trong `/tmp` đã bị dọn, tạo lại trên rank 0 từ thư mục gốc repo, rồi chạy lại lệnh `rsync`. Dùng Python của môi trường vừa kiểm tra ở bước 1.

```bash
cd ~/cyberattack_detection
PY=/tmp/unsw-ddp-venv/bin/python3
[ -x "$PY" ] || PY="$PWD/.venv-ddp/bin/python"
"$PY" -m unsw.run prepare --seed 42 \
--train-csv 'CSV Files/Training and Testing Sets/UNSW_NB15_training-set.csv' \
--test-csv 'CSV Files/Training and Testing Sets/UNSW_NB15_testing-set.csv' \
--output /tmp/unsw-ddp-official
```

## 3. Đồng bộ trainer và kiểm tra import

Trên **rank 0** (`172.31.31.153`), copy bản trainer đã kiểm tra sang rank 1. Nhập passphrase SSH khi được hỏi.

```bash
cd ~/cyberattack_detection
scp -i ~/.ssh/ddp_sync_ed25519 -o IdentitiesOnly=yes \
  archive/distributed_training_starter/src/train_baseline.py \
  ddp-canh@172.31.27.44:/home/ddp-canh/cyberattack_detection/archive/distributed_training_starter/src/
```

Trên **rank 1** (`172.31.27.44`), kiểm tra file và chạy thử import:

```bash
cd ~/cyberattack_detection
grep -nE '^from (cyberattack_detection\.)?unsw\.' \
  archive/distributed_training_starter/src/train_baseline.py
.venv-ddp/bin/python -m archive.distributed_training_starter.src.train_baseline --help
```

Kết quả đúng hiển thị `from unsw.data` và `from unsw.model`, rồi đến danh sách tham số của trainer. Nếu vẫn thấy `from cyberattack_detection.unsw` hoặc lỗi import, kiểm tra lại kết quả `scp` trên rank 0 trước khi chạy tiếp.

## 4. Mở hai terminal và chạy train

Giữ một terminal **rank 0** trên `ip-172-31-31-153`. Nếu prompt của terminal thứ hai đã là `ddp-canh@ip-172-31-27-44`, bạn đã ở **rank 1** và có thể bỏ qua lệnh SSH.

Nếu chưa vào rank 1, mở một terminal thứ hai **trên rank 0** (`ip-172-31-31-153`) và kết nối:

```bash
ssh -i ~/.ssh/ddp_sync_ed25519 -o IdentitiesOnly=yes ddp-canh@172.31.27.44
```

Đồng bộ script từ **rank 0** sang rank 1:

```bash
scp -i ~/.ssh/ddp_sync_ed25519 -o IdentitiesOnly=yes archive/distributed_training_starter/run_two_nodes.sh ddp-canh@172.31.27.44:/home/ddp-canh/cyberattack_detection/archive/distributed_training_starter/
```

Trên cả hai máy, chạy đúng một dòng sau. Script tự chọn rank theo hostname.

```bash
bash ~/cyberattack_detection/archive/distributed_training_starter/run_two_nodes.sh
```

Nếu báo `EADDRINUSE`, kiểm tra tiến trình chiếm cổng trên rank 0 trước khi chạy thêm. Nếu lượt trước đang train, theo dõi log ở bước 5. Với một lượt mới, đặt cùng `DDP_RUN` trên cả hai máy. Có thể đặt cùng `DDP_PORT` nếu cần dùng cổng khác đã mở giữa hai node.

## 5. Xem kết quả trên rank 0

```bash
cd ~/cyberattack_detection
RUN=archive/distributed_training_starter/outputs/two_nodes_official_s42_a050
tail -n 25 "$RUN/training.log"
cat "$RUN/test_per_class.csv"
ls -lh "$RUN/best.pt" "$RUN/history.csv" "$RUN/results.json"
```

## Chạy với split raw chính thức

Chuẩn bị split theo mục 5.1 của [baseline.md](../../baseline.md) rồi đồng bộ cả thư mục `experiments/data_s42/` sang rank 1. Trong lệnh bước 4, dùng `--data experiments/data_s42/data.npz`, bỏ `--allow-other-split`, đổi thành `--epochs 30` và dùng thư mục output mới. Chạy α = 0,25 làm đối chứng và chọn α dựa trên validation trước khi thêm `--test` cho lượt đánh giá cuối.

## Chạy nhiều lượt để so sánh

Để chạy tự động toàn bộ **10 lượt validation**, đồng bộ ba file từ rank 0:

```bash
cd ~/cyberattack_detection
rsync -aPR -e 'ssh -i ~/.ssh/ddp_sync_ed25519 -o IdentitiesOnly=yes' \
  archive/distributed_training_starter/src/train_baseline.py \
  archive/distributed_training_starter/run_two_nodes.sh \
  archive/distributed_training_starter/run_all_comparisons.sh \
  ddp-canh@172.31.27.44:/home/ddp-canh/cyberattack_detection/
```

Chạy cùng lệnh trên cả hai node:

```bash
bash ~/cyberattack_detection/archive/distributed_training_starter/run_all_comparisons.sh suite01
```

Script dùng dữ liệu seed 42 và 43 trong `/tmp`. Nếu thiếu, nó tự chuẩn bị từ hai CSV nguồn trong repo trên máy đó. Rank 0 chạy đối chứng một tiến trình, sau đó hai máy chạy chín lượt DDP. Các lượt DDP dùng TCP `29611–29619` từ rank 1 tới rank 0, cùng kết nối Gloo giữa hai máy. Nếu cần đổi dải cổng, đặt cùng `DDP_BASE_PORT` trên cả hai máy. Mỗi lần chạy trọn bộ dùng cùng một tag mới trên hai máy.

Sau khi hoàn tất, bảng tổng hợp nằm trên rank 0 ở `archive/distributed_training_starter/outputs/comparison_suite01.csv`. Nếu muốn chạy từng lượt riêng, dùng các lệnh bên dưới.

Sau khi cập nhật, chạy lại lệnh `scp` ở bước 3 và 4 để đồng bộ cả trainer lẫn launcher. Trong mỗi terminal, đặt:

```bash
RUNNER=~/cyberattack_detection/archive/distributed_training_starter/run_two_nodes.sh
```

**Chỉ trên rank 0**, chạy đối chứng một tiến trình. Dùng hai CPU thread để khớp tổng ngân sách hai thread của hai rank.

```bash
DDP_SINGLE=1 DDP_THREADS=2 DDP_ALPHA=0.25 DDP_TEST=0 DDP_RUN=cmp_r1_a025 bash "$RUNNER"
```

**Trên cả hai node**, chạy từng dòng tương ứng, đợi lượt đó kết thúc ở cả hai terminal rồi mới chạy dòng kế tiếp. Các lượt dùng cùng split 42, 8 epoch và chỉ đánh giá validation.

```bash
DDP_ALPHA=0.25 DDP_TEST=0 DDP_RUN=cmp_r2_a025 bash "$RUNNER"
DDP_ALPHA=0.50 DDP_TEST=0 DDP_RUN=cmp_r2_a050 bash "$RUNNER"
DDP_ALPHA=0.75 DDP_TEST=0 DDP_RUN=cmp_r2_a075 bash "$RUNNER"
DDP_ALPHA=0.25 DDP_BATCH=512 DDP_TEST=0 DDP_RUN=cmp_r2_b512 bash "$RUNNER"
DDP_ALPHA=0.25 DDP_SAMPLING=stratified DDP_TEST=0 DDP_RUN=cmp_r2_stratified bash "$RUNNER"
```

- So sánh `cmp_r1_a025` với `cmp_r2_a025` để đo thời gian và throughput. Hai tiến trình nằm trên hai máy, nên kết quả bao gồm chi phí mạng.
- So sánh ba mức α để đo ảnh hưởng của trọng số lớp. So sánh batch 256 và 512 với cùng số epoch. Batch 512 thực hiện ít bước Adam hơn.
- So sánh `cmp_r2_stratified` với `cmp_r2_a025` để đo cách tạo batch. Chế độ stratified rải các mẫu của mỗi lớp dọc theo epoch theo tỷ lệ gốc, xáo thứ tự mẫu trong mỗi lớp và dùng mỗi dòng đúng một lần. Nó giảm việc các mẫu hiếm dồn vào vài batch. Hai rank vẫn chia batch bằng lát cắt rời nhau.

Để kiểm tra độ ổn định theo **cách chia train/validation**, chạy lại lệnh chuẩn bị ở bước 2 với `--seed 43` và `--output /tmp/unsw-ddp-official-s43`, rồi đồng bộ thư mục mới sang rank 1. Trên cả hai máy chạy:

```bash
DDP_SEED=43 DDP_DATA=/tmp/unsw-ddp-official-s43/data.npz DDP_ALPHA=0.25 DDP_TEST=0 DDP_RUN=cmp_r2_split43 bash "$RUNNER"
```

So sánh với `cmp_r2_a025`. Split 43 đổi các nhóm mẫu vào train/validation và seed huấn luyện. Tập test CSV giữ nguyên. Có thể lặp với seed 44. Với split raw chính thức, dùng `DDP_BASELINE_SPLIT=1`, `DDP_DATA=experiments/data_s42/data.npz` và `DDP_EPOCHS=30`.

Trên rank 0, in bảng tổng hợp:

```bash
cd ~/cyberattack_detection
python3 - <<'PY'
import csv
import json
from pathlib import Path

root = Path('archive/distributed_training_starter/outputs')
print('run                          accuracy  macro_F1  rare_F1  wall_s  rows/s')
for path in sorted(root.glob('cmp_*/results.json')):
    result = json.loads(path.read_text())
    val = result['validation']
    with path.with_name('history.csv').open() as stream:
        history = list(csv.DictReader(stream))
    rates = [float(row['rows_per_second']) for row in history]
    rare = '-' if val['rare_macro_f1'] is None else f"{val['rare_macro_f1']:.4f}"
    print(f"{path.parent.name:28} {val['accuracy']:8.4f} {val['macro_f1']:9.4f} "
          f"{rare:>8} {result['training_wall_seconds']:7.1f} {sum(rates)/len(rates):7.0f}")
PY
```

Dùng `validation_per_class.csv` để đối chiếu recall và false negatives của từng lớp hiếm. Sau khi chốt cấu hình trên validation, chạy lại với `DDP_TEST=1` và một tên `DDP_RUN` mới để xuất báo cáo test.

### So sánh cách cập nhật model chung

Đồng bộ trainer và launcher mới theo bước 3 và 4. Trên **cả hai node**, chạy từng dòng rồi chờ cả hai terminal kết thúc trước khi chạy dòng tiếp theo. Ba lượt dùng cùng SGD không momentum, learning rate 0,01 và split 42.

```bash
DDP_OPTIMIZER=sgd DDP_LR=0.01 DDP_ALPHA=0.25 DDP_SYNC_INTERVAL=1 DDP_TEST=0 DDP_RUN=cmp_update_grad1 bash "$RUNNER"
DDP_OPTIMIZER=sgd DDP_LR=0.01 DDP_ALPHA=0.25 DDP_SYNC_INTERVAL=4 DDP_TEST=0 DDP_RUN=cmp_update_model4 bash "$RUNNER"
DDP_OPTIMIZER=sgd DDP_LR=0.01 DDP_ALPHA=0.25 DDP_SYNC_INTERVAL=8 DDP_TEST=0 DDP_RUN=cmp_update_model8 bash "$RUNNER"
```

- **Interval 1** dùng DDP all-reduce gradient ở mỗi bước, rồi SGD cập nhật trên mọi rank.
- **Interval 4 và 8** dùng Local SGD. Mỗi rank cập nhật trọng số bằng dữ liệu của mình trong 4 hoặc 8 bước, sau đó all-reduce và lấy trung bình trọng số giữa hai rank. Batch cuối epoch luôn được đồng bộ trước validation.
- So sánh ba lượt trên với nhau để đo ảnh hưởng của tần suất và cách đồng bộ. Đọc macro-F1, F1 và false negatives của lớp hiếm cùng thời gian train. Với cùng 8 epoch, so sánh với lượt Adam chỉ khi bạn muốn đo thêm ảnh hưởng của việc đổi optimizer.
