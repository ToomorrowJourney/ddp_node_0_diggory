# Hướng dẫn từ đầu: node 1 gửi feature CSV, node 0 detect, laptop xem web

Làm lần lượt từ bước 1. Tài liệu bao gồm thiết lập SSH, môi trường Python, dữ liệu, checkpoint, chạy web, mở trình duyệt, tạo request và đọc CSV. Mỗi khối lệnh ghi rõ chạy trên laptop hay cloud.

Web dùng [web_demo.py](web_demo.py), dashboard dùng [web_dashboard.html](web_dashboard.html), monitor dùng [node_monitor.py](node_monitor.py).

**Kiến trúc hiện tại:** node 1 đọc các feature từ CSV và gửi từng flow; node 0 tiền xử lý, chạy checkpoint và lưu kết quả; laptop chỉ mở dashboard. Đây là giả lập monitor bằng CSV, không phải bắt traffic thật. Không cần chạy lại DDP nếu checkpoint phù hợp đã có.

```text
NODE 1 (172.31.27.44)
  node_monitor.py → đọc 42 feature gốc từ CSV
           |
           | HTTP POST + Bearer token qua mạng nội bộ
           v
NODE 0 (172.31.31.153)
  172.31.31.153:8002 → preprocessor → 194 đặc trưng → checkpoint MLP
           |
  127.0.0.1:8001 → dashboard và lịch sử kết quả
           |
           | SSH tunnel
           v
LAPTOP → trình duyệt chỉ xem, nhận realtime qua SSE
```

## 1. Phân biệt máy và terminal

Bạn dùng các cửa sổ sau:

| Terminal | Nơi chạy | Mục đích | Giữ mở khi nào? |
|---|---|---|---|
| A — cloud | SSH vào node 0 | Chuẩn bị và chạy web | Khi server đang chạy |
| B — tunnel | Laptop | Chuyển cổng laptop tới cloud | Khi truy cập web |
| C — quản trị | Laptop | SSH/SCP tới hai node, tải kết quả | Khi cần thao tác |
| D — monitor | SSH vào node 1 | Đọc CSV, gửi flow về node 0 | Khi giả lập đang chạy |

```text
Trình duyệt / curl trên LAPTOP
        http://127.0.0.1:18081
                    |
             SSH tunnel ở B
                    |
Web Python trên CLOUD NODE 0
         127.0.0.1:8001
                    |
       data.npz + checkpoint best.pt
```

**`127.0.0.1` là chính máy đang chạy lệnh.** Trong A, nó là cloud; trong B/C và trình duyệt laptop, nó là laptop. Cổng `18081` thuộc laptop; cổng `8001` thuộc cloud.

Cấu hình hiện tại của dự án:

| Mục | Giá trị |
|---|---|
| Hostname node 0 | `ip-172-31-31-153` |
| IP nội bộ node 0 | `172.31.31.153` |
| Tài khoản cloud | `ddp-canh` |
| Repo trên cloud | `/home/ddp-canh/cyberattack_detection` |
| Alias SSH node 0 trên laptop | `ddp-node-0` |
| Alias SSH node 1 trên laptop | `ddp-node-1` (HostName `172.31.27.44`, ProxyJump `ddp-node-0`) |
| API nhận dữ liệu node 1 | `http://172.31.31.153:8002` |
| Checkpoint DDP có sẵn | `archive/distributed_training_starter/outputs/cmp_suite01_r2_stratified/best.pt` |

IP `172.31.31.153` là IP nội bộ. Nếu laptop không cùng mạng/VPN, dùng **Public IPv4 hoặc DNS công khai** của node 0 để SSH. Không nhập IP nội bộ đó vào trình duyệt laptop để mở web.

Các lệnh laptop dưới đây dùng Bash/Zsh trên Linux/macOS; Windows có thể dùng WSL với `ssh`, `curl`, `python3`. Cloud dùng Bash trên Linux. Không sao chép dấu prompt `$` hoặc tên máy vào lệnh.

## 2. Laptop: thiết lập SSH tới node 0

### 2.1. Thông tin cần có

- Node 0 đang bật, có địa chỉ laptop truy cập được.
- Public IPv4/DNS, hoặc địa chỉ qua VPN/bastion đã cấu hình.
- Tài khoản SSH đúng; trong môi trường này là `ddp-canh`.
- Private key tương ứng, ví dụ file `.pem` đã dùng để SSH vào máy.
- Quyền kết nối tới cổng SSH, thường là TCP 22, từ laptop.

Với EC2, lấy Public IPv4/DNS từ thông tin instance, kiểm tra inbound SSH của Security Group. Nếu máy chỉ có IP riêng, cần dùng đường VPN/bastion của hệ thống. Web bind vào loopback; dùng tunnel theo hướng dẫn thì **không cần mở inbound cổng 8001 hoặc 18081**.

### 2.2. Nếu đã có alias SSH

**Trên laptop**, thử:

```bash
ssh ddp-node-0
```

Nếu vào được cloud, chuyển sang bước 3. Nếu báo `Could not resolve hostname ddp-node-0`, tạo alias theo bước tiếp theo.

### 2.3. Nếu chưa có alias

**Trên laptop**, tạo thư mục SSH và mở cấu hình:

```bash
mkdir -p ~/.ssh
chmod 700 ~/.ssh
nano ~/.ssh/config
```

Thêm đoạn sau, giữ nguyên các mục khác đang có. Thay `PUBLIC_IP_OR_DNS` và đường dẫn private key bằng giá trị thật; sửa `User` nếu tài khoản khác:

```sshconfig
Host ddp-node-0
    HostName PUBLIC_IP_OR_DNS
    User ddp-canh
    IdentityFile ~/.ssh/your-cloud-key.pem
    IdentitiesOnly yes
    ServerAliveInterval 30
    ServerAliveCountMax 3
```

Với nano: `Ctrl+O`, `Enter` để lưu; `Ctrl+X` để thoát. File key phải tồn tại tại đường dẫn `IdentityFile`; không chép nội dung key vào file config.

Sửa đường dẫn key trong lệnh dưới cho khớp rồi chạy:

```bash
chmod 600 ~/.ssh/config
chmod 600 ~/.ssh/your-cloud-key.pem
ssh ddp-node-0
```

Lần đầu kết nối, đối chiếu fingerprint với thông tin máy bạn quản lý trước khi chấp nhận. Nếu hỏi passphrase, nhập mật khẩu của private key; không thấy ký tự hiện ra khi nhập là bình thường.

**Kết quả cần đạt:** prompt đã chuyển sang cloud. Cửa sổ này từ đây gọi là **A**.

## 3. Terminal A — cloud: kiểm tra repo và CSV nguồn

Sau khi SSH thành công, chạy:

```bash
hostname
whoami
cd ~/cyberattack_detection
pwd
python3 --version
ls -lh archive/distributed_training_starter/web_demo.py
ls -lh 'CSV Files/Training and Testing Sets/UNSW_NB15_training-set.csv'
ls -lh 'CSV Files/Training and Testing Sets/UNSW_NB15_testing-set.csv'
```

Trên node 0 hiện tại, hostname dự kiến là `ip-172-31-31-153`; thư mục là `/home/ddp-canh/cyberattack_detection`.

Nếu `cd` thất bại, dùng đường dẫn repo thực tế. Nếu chưa có repo, clone từ URL repo của bạn hoặc chép repo từ laptop trước khi tiếp tục. Nếu thiếu CSV, đưa hai file vào đúng thư mục trên. Chú ý tên có dấu cách, dấu gạch nối và gạch dưới.

**Mọi lệnh Python bên dưới đều chạy từ gốc repo**, không chạy bên trong `archive/distributed_training_starter`.

Web dùng `datetime.UTC`, nên cần **Python 3.11 trở lên**; môi trường đã kiểm tra dùng Python 3.12. Nếu `python3` cũ hơn, cài/chọn bản phù hợp rồi dùng bản đó để tạo môi trường.

## 4. Terminal A — cloud: tạo môi trường Python

**Trên node 0 hiện tại, `.venv-ddp` đã có đủ thư viện và đã được kiểm tra.** Bạn có thể dùng ngay, không cần tạo `.venv-web` hoặc cài thêm gói hệ thống:

```bash
cd ~/cyberattack_detection &&
  source .venv-ddp/bin/activate &&
  python -c 'from datetime import UTC; import torch, numpy, pandas, sklearn, joblib; print("Imports: OK")'
```

Nếu thấy `Imports: OK`, chuyển thẳng sang **bước 5**. Các bước tiếp theo dùng `python` của `.venv-ddp`; lần sau mở lại terminal cũng kích hoạt `.venv-ddp`.

Nếu đã thử tạo `.venv-web` và gặp `ensurepip is not available`, thư mục đó mới được tạo dở, chưa có `bin/activate`. Vì vậy lỗi `activate: No such file or directory` và `python: command not found` là lỗi tiếp nối. Không cần cài `python-is-python3` để xử lý trường hợp này; kích hoạt môi trường hoạt động như khối trên.

### 4.1. Tạo môi trường riêng cho web

Chỉ thực hiện mục này nếu muốn môi trường mới hoặc chưa có môi trường dùng được. Các lệnh nối bằng `&&` để dừng ngay khi có lỗi, tránh tiếp tục cài thư viện khi môi trường chưa được tạo.

```bash
cd ~/cyberattack_detection &&
  python3 -m venv .venv-web &&
  source .venv-web/bin/activate &&
  python -m pip install --upgrade pip &&
  python -m pip install numpy pandas scikit-learn joblib &&
  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Chờ từng lệnh hoàn tất rồi mới chạy lệnh tiếp. PyTorch CPU đủ cho web này; không cần GPU hay Flower.

Nếu báo thiếu `ensurepip`, ưu tiên dùng môi trường đã có ở đầu bước 4. Nếu vẫn muốn tạo mới, trên Ubuntu/Debian có quyền quản trị, cài đúng gói venv mà thông báo lỗi yêu cầu. Với Python 3.12 trên máy hiện tại:

```bash
sudo apt-get update &&
  sudo apt-get install python3.12-venv
```

Sau khi cài thành công, chạy lại toàn bộ khối tạo môi trường ở 4.1; không cần xóa thư mục `.venv-web` đã tạo dở. Nếu dùng Python phiên bản khác, chọn gói venv tương ứng. Nếu không có quyền sudo, dùng môi trường hiện có hoặc nhờ quản trị viên cài gói cần thiết.

Kiểm tra:

```bash
python - <<'PYTHON'
import sys
from datetime import UTC
import numpy
import pandas
import sklearn
import joblib
import torch

print('Python:', sys.version)
print('Executable:', sys.executable)
print('PyTorch:', torch.__version__)
print('Imports: OK')
PYTHON
```

**Kết quả cần đạt:** `Imports: OK`; đường dẫn Python nằm trong `.venv-web`.

### 4.2. Tùy chọn: dùng môi trường cũ

Nếu không tạo `.venv-web`, có thể dùng `.venv-ddp` trong repo:

```bash
cd ~/cyberattack_detection
source .venv-ddp/bin/activate
python -c 'from datetime import UTC; import torch, numpy, pandas, sklearn, joblib; print("Imports: OK")'
```

Môi trường benchmark cũ từng nằm tại `/tmp/unsw-ddp-venv`. Chỉ dùng nếu nó còn tồn tại và kiểm tra import thành công. `/tmp` có thể bị dọn sau khi khởi động lại máy.

Từ đây, `python` là Python của môi trường đã kích hoạt. Mỗi lần mở lại terminal cloud cần `cd` vào repo và chạy lại lệnh `source` tương ứng.

## 5. Terminal A — cloud: chuẩn bị dữ liệu từ đầu

Dùng thư mục riêng trong repo để không phụ thuộc `/tmp`. Nếu `experiments/web_demo_s42` chứa kết quả cần giữ, đổi sang tên mới và dùng nhất quán ở các bước sau. `prepare` ghi lại các artifact trong thư mục đích.

```bash
cd ~/cyberattack_detection
python -m unsw.run prepare \
  --seed 42 \
  --limit-per-class 0 \
  --train-csv 'CSV Files/Training and Testing Sets/UNSW_NB15_training-set.csv' \
  --test-csv 'CSV Files/Training and Testing Sets/UNSW_NB15_testing-set.csv' \
  --output experiments/web_demo_s42
```

Trong lúc chuẩn bị có thể không có log liên tục. Chờ lệnh hoàn tất rồi kiểm tra:

```bash
ls -lh experiments/web_demo_s42
python - <<'PYTHON'
from unsw.data import load

data = load('experiments/web_demo_s42/data.npz')
for split in ('train', 'val', 'test'):
    print(split, data[f'X_{split}'].shape, data[f'y_{split}'].shape)
print('Labels:', data['labels'])
PYTHON
```

Với hai CSV hiện có, seed 42 và không giới hạn mẫu, kết quả đã kiểm tra:

| Tập | Số dòng | Số đặc trưng sau tiền xử lý |
|---|---:|---:|
| Train để học | 140.273 | 194 |
| Validation | 35.068 | 194 |
| Test | 82.332 | 194 |

Đầu ra gồm `data.npz`, `labels.json`, `audit.json`, `preprocess.joblib`. Nếu chuyển dữ liệu sang máy khác, giữ cả thư mục; hàm nạp cần `labels.json` cạnh `data.npz`.

Để dùng checkpoint DDP có sẵn ở bước 6.1, giữ đúng CSV nguồn, seed 42 và quy trình tiền xử lý của lượt train. Không đổi sang raw split, nhãn gộp hoặc giới hạn mẫu. Trùng số cột và số lớp chưa chứng minh tiền xử lý giống nhau. Nguồn dữ liệu của lượt train được ghi trong [command.md](command.md).

## 6. Terminal A — cloud: chọn hoặc tạo checkpoint

### 6.1. Dùng checkpoint DDP có sẵn

```bash
ls -lh archive/distributed_training_starter/outputs/cmp_suite01_r2_stratified/best.pt
export WEB_DATA="$PWD/experiments/web_demo_s42/data.npz"
export WEB_CHECKPOINT="$PWD/archive/distributed_training_starter/outputs/cmp_suite01_r2_stratified/best.pt"
```

Nếu tồn tại, chuyển tới 6.3. Đây là checkpoint của lượt DDP batch phân tầng. Tại thời điểm kiểm tra tài liệu, checkpoint lưu epoch 8, đầu vào 194 đặc trưng.

### 6.2. Nếu chưa có checkpoint: tạo mới trên một máy

Đây là lựa chọn thay cho 6.1. Lệnh dùng trainer `train_baseline` để tạo checkpoint tương thích với web trên dữ liệu vừa chuẩn bị. Nó chạy **một tiến trình CPU**, không phải benchmark DDP hai máy.

```bash
cd ~/cyberattack_detection
export WEB_DATA="$PWD/experiments/web_demo_s42/data.npz"
export WEB_RUN="$PWD/archive/distributed_training_starter/outputs/web_fresh_$(date -u +%Y%m%dT%H%M%S)_$$"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python \
  -m archive.distributed_training_starter.src.train_baseline \
  --data "$WEB_DATA" \
  --output "$WEB_RUN" \
  --seed 42 \
  --epochs 8 \
  --global-batch-size 256 \
  --alpha 0.25 \
  --sampling stratified \
  --device cpu \
  --allow-other-split
```

Cần `--allow-other-split` vì dùng hai CSV chính thức, còn trainer mặc định kiểm tra bộ raw split riêng của baseline. Trainer chọn checkpoint theo validation macro F1. Không cần `--test` để chọn cấu hình.

Chờ train hoàn tất thành công, rồi chạy:

```bash
export WEB_CHECKPOINT="$WEB_RUN/best.pt"
ls -lh "$WEB_CHECKPOINT"
```

Nếu muốn checkpoint từ DDP hai máy, làm theo [command.md](command.md) rồi đặt `WEB_CHECKPOINT` tới file của lượt đã hoàn tất. Trainer cần output mới; nếu gặp `FileExistsError`, chọn tên mới để giữ kết quả cũ.

### 6.3. Kiểm tra checkpoint và dữ liệu trước khi mở web

Chạy trong **cùng A** đã đặt `WEB_DATA`, `WEB_CHECKPOINT`:

```bash
python - <<'PYTHON'
import os
import torch
from unsw.data import load
from unsw.model import model

data = load(os.environ['WEB_DATA'])
state = torch.load(os.environ['WEB_CHECKPOINT'], map_location='cpu', weights_only=True)
required = {'model_state_dict', 'epoch', 'input_dim', 'labels'}
missing = required.difference(state)
if missing:
    raise SystemExit(f'Checkpoint sai định dạng; thiếu khóa: {sorted(missing)}')
if state['labels'] != data['labels']:
    raise SystemExit('Mapping nhãn của checkpoint và dữ liệu khác nhau.')
if state['input_dim'] != data['X_test'].shape[1]:
    raise SystemExit('Số đặc trưng của checkpoint và dữ liệu khác nhau.')
net = model(state['input_dim'], n_classes=len(state['labels']))
net.load_state_dict(state['model_state_dict'])
print('Data:', os.environ['WEB_DATA'])
print('Checkpoint:', os.environ['WEB_CHECKPOINT'])
print('Epoch:', state['epoch'])
print('Features:', state['input_dim'])
print('Checkpoint + data: OK')
PYTHON
```

**Kết quả cần đạt:** `Checkpoint + data: OK`.

Web yêu cầu khóa `model_state_dict`, `epoch`, `input_dim`, `labels`, và dựng MLP theo mặc định hiện tại: bốn tầng 512–256–128–64. Không chọn ngẫu nhiên file có tên `best.pt`: checkpoint từ `python -m unsw.run centralized`/`ddp` dùng khóa `state_dict` và metadata khác; checkpoint binary cũ cũng không phù hợp. Kiến trúc khác có thể báo `size mismatch` dù đúng số đặc trưng.

## 7. Terminal A — cloud: khởi động web

### 7.1. Kiểm tra cổng trước

```bash
curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:8001/
```

- Nếu HTML chứa `Theo dõi kết quả phát hiện`, web đã chạy. Muốn dùng web đó thì bỏ qua 7.2, sang bước 8. Trang chủ hiển thị epoch; muốn xác định checkpoint cụ thể cần kiểm tra lệnh khởi động của tiến trình.
- Nếu báo `Connection refused`, chưa có dịch vụ nghe ở cổng này; sang 7.2.
- Nếu cổng trả web demo cũ, dừng tiến trình do bạn khởi động rồi chạy bản mới ở 7.2. Nếu cổng thuộc ứng dụng khác, chọn `WEB_PORT=18001` để chạy riêng.

### 7.2. Chạy server

Dùng hai biến đã đặt ở bước 6:

```bash
cd ~/cyberattack_detection
bash archive/distributed_training_starter/run_web.sh
```

Chờ hai dòng:

```text
Sensor ingest listening on http://172.31.31.153:8002
Demo listening on http://127.0.0.1:8001
```

**Giữ A mở.** Lệnh không trả prompt vì server đang phục vụ request. Không gõ các lệnh laptop vào cửa sổ này. Request có thể tạo access log ở A.

Script chọn `.venv-ddp`, hoặc `.venv-web` nếu môi trường đầu không có. Nó dùng `WEB_DATA`, `WEB_CHECKPOINT` nếu bạn đã export; mặc định là dữ liệu và checkpoint đã chuẩn bị trong hướng dẫn này. Nó tạo token trong `archive/distributed_training_starter/outputs/web_runtime/ingest.token`, quyền 600, và giữ token cũ khi chạy lại.

Web cổng 8001 chỉ cho xem. API ingest cổng 8002 bind vào IP nội bộ node 0, yêu cầu Bearer token. Trong Security Group/firewall, nếu chưa có kết nối nội bộ phù hợp, cho phép **TCP 8002 từ node 1 (`172.31.27.44/32` hoặc Security Group của node 1)**. Không mở API này ra Internet.

Nếu dùng cổng web khác, chạy `WEB_PORT=18001 bash archive/distributed_training_starter/run_web.sh`, rồi sửa cổng đích tunnel. Cổng ingest vẫn là 8002. Có thể đổi bằng `WEB_INGEST_PORT`; khi đó URL của monitor phải đổi theo.

Nếu mới mở lại A, kích hoạt môi trường và đặt lại `WEB_DATA`, `WEB_CHECKPOINT` theo đường dẫn thật. Với checkpoint tạo mới, dùng đường dẫn output đã in ở 6.3.


## 8. Terminal B — laptop: mở tunnel để xem dashboard

Nếu tunnel hiện tại đã hoạt động, **giữ nguyên**, không cần tạo lại chỉ vì đổi mã web. Ví dụ tunnel trước in `http://127.0.0.1:59912` thì tiếp tục mở URL đó sau khi node 0 khởi động bản web mới.

Nếu chưa có tunnel, mở ứng dụng Terminal trên laptop và chạy nguyên khối sau. Python chọn cổng local đang trống để tránh các cổng bị VS Code giữ:

```bash
WEB_LOCAL_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])') &&
printf '\nMở trình duyệt tại: http://127.0.0.1:%s\n\n' "$WEB_LOCAL_PORT" &&
ssh -S none -N \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -L "127.0.0.1:${WEB_LOCAL_PORT}:127.0.0.1:8001" \
  ddp-node-0
```

Nhập passphrase. Nếu không có lỗi và không trả prompt, tunnel đang chạy. Giữ B mở và mở **đúng URL được in ra**. Nếu web node 0 dùng cổng 18001, thay số `8001` bên phải trong `-L` bằng `18001`.

Laptop chỉ cần tunnel tới cổng dashboard, không forward cổng ingest 8002.

## 9. Chuẩn bị CSV đại diện để monitor gửi

Monitor dùng Python tiêu chuẩn, không cần PyTorch, pandas hoặc môi trường venv trên node 1. Nó đọc CSV rồi chỉ gửi các trường trong schema của model, bỏ `id`, `label`, `attack_cat` và các cột khác.

Có thể dùng ngay CSV test chính thức. Để dễ quan sát nhiều lớp trong thời gian ngắn, tạo file 50 flow (tối đa 5 dòng mỗi lớp) trên **node 0**, trong một terminal SSH khác nếu A đang chạy server:

```bash
cd ~/cyberattack_detection
source .venv-ddp/bin/activate
python - <<'PYTHON'
from pathlib import Path
import pandas as pd
from unsw.data import features

out = Path('archive/distributed_training_starter/outputs/web_runtime')
out.mkdir(parents=True, exist_ok=True)
source = pd.read_csv('CSV Files/Training and Testing Sets/UNSW_NB15_testing-set.csv')
rows = source.groupby('attack_cat', sort=False).head(5)
features(rows).to_csv(out / 'monitor_demo.csv', index=False)
print('Đã tạo:', out / 'monitor_demo.csv', 'số flow:', len(rows))
PYTHON
```

File chỉ chứa 42 feature gốc; nhãn thật đã bị loại. Việc chọn dòng theo lớp chỉ để có dữ liệu đại diện, không buộc model dự đoán đúng lớp đó. Không chọn mẫu dựa trên kết quả dự đoán.

## 10. Chuyển file và khởi động monitor trên node 1

### 10.1. Nếu node 0 đã được phép SSH sang node 1

Trên node 0, sau khi web/API và CSV mẫu đã sẵn sàng:

```bash
cd ~/cyberattack_detection
python3 archive/distributed_training_starter/start_node1_demo.py
```

Script chuyển monitor, CSV và token; kiểm tra API; chạy monitor nền trên node 1 với nhịp 2 giây, lặp CSV. Nếu mạng nội bộ chưa mở cổng 8002, nó thử SSH reverse forwarding để chuyển dữ liệu qua kết nối SSH hiện có, không yêu cầu mở cổng cloud mới. Khi thành công, script in PID monitor và đường dẫn log.

Trong môi trường hiện tại, node 1 **đã chấp nhận** key `~/.ssh/ddp_sync_ed25519`, nhưng private key có passphrase. SSH batch sẽ thất bại nếu key chưa được nạp vào agent. Nếu agent dùng chung `/tmp/unsw-monitor-agent.sock` đã được tạo, chạy trên **node 0**:

```bash
SSH_AUTH_SOCK=/tmp/unsw-monitor-agent.sock ssh-add ~/.ssh/ddp_sync_ed25519
```

Nhập passphrase trực tiếp trong terminal. Khi thấy `Identity added`, chạy lại `python3 archive/distributed_training_starter/start_node1_demo.py`. Script tự dùng socket agent này nếu không có `SSH_AUTH_SOCK` khác.

Nếu chưa có agent, có thể tạo trước bằng `ssh-agent -a /tmp/unsw-monitor-agent.sock`, rồi chạy lệnh ssh-add ở trên. Nếu socket đã tồn tại, dùng agent hiện có; không chạy thêm một agent cùng đường dẫn.

Chỉ khi node 1 **chưa chấp nhận public key**, mới cần bước cấp quyền dưới đây. Lỗi `Permission denied (publickey)` một mình chưa phân biệt được key chưa được cấp quyền với key còn khóa. Nếu muốn cho node 0 tự triển khai, chạy trên **laptop** đoạn sau để thêm public key node 0 vào node 1:

```bash
PUBKEY=$(ssh ddp-node-0 'cat ~/.ssh/ddp_sync_ed25519.pub') &&
printf '%s\n' "$PUBKEY" | ssh ddp-node-1 'umask 077; mkdir -p ~/.ssh; cat >> ~/.ssh/authorized_keys'
```

Đoạn này chỉ chuyển public key; private key vẫn nằm trên node 0. Sau khi cấp quyền, chạy lại script triển khai trên node 0. Nếu không muốn cấp quyền này, dùng cách chuyển qua laptop dưới đây.

Khi monitor chạy nền, xem log bằng:

```bash
ssh ddp-node-1 'tail -n 10 ~/unsw-monitor/monitor.log'
```

Lệnh xem log trên chạy ở laptop. Nếu script báo `already_running`, monitor đã chạy, không cần mở thêm một bản trong bước 11.

### 10.2. Nếu triển khai bằng alias SSH trên laptop

Cấu hình SSH trên **laptop** phải có alias bạn đã cung cấp:

```sshconfig
Host ddp-node-1
    HostName 172.31.27.44
    User ddp-canh
    IdentityFile ~/.ssh/ddp_canh_ed25519
    IdentitiesOnly yes
    ProxyJump ddp-node-0
```

Giữ nguyên alias `ddp-node-0` đang hoạt động. Kiểm tra:

```bash
ssh ddp-node-1 hostname
```

Kỳ vọng hostname node 1 là `ip-172-31-27-44`. `ProxyJump` chỉ là đường SSH quản trị từ laptop; monitor gửi HTTP trực tiếp qua mạng nội bộ từ node 1 sang node 0.

Chạy trên **laptop** để tạo thư mục nhận và chuyển ba file. `scp -3` chuyển giữa hai node thông qua laptop, dùng đúng alias/key/ProxyJump trên laptop:

```bash
ssh ddp-node-1 'mkdir -p ~/unsw-monitor; chmod 700 ~/unsw-monitor'
scp -3 ddp-node-0:cyberattack_detection/archive/distributed_training_starter/node_monitor.py \
  ddp-node-1:unsw-monitor/node_monitor.py
scp -3 ddp-node-0:cyberattack_detection/archive/distributed_training_starter/outputs/web_runtime/monitor_demo.csv \
  ddp-node-1:unsw-monitor/monitor_demo.csv
scp -3 ddp-node-0:cyberattack_detection/archive/distributed_training_starter/outputs/web_runtime/ingest.token \
  ddp-node-1:unsw-monitor/ingest.token
ssh ddp-node-1 'chmod 600 ~/unsw-monitor/ingest.token'
```

Token trên hai node phải giống nhau. Không đưa token vào Git hoặc dán token lên chat. File token nằm trong thư mục runtime được bỏ qua bởi Git.

## 11. Terminal D — node 1: chạy giả lập monitor

Từ laptop mở một cửa sổ terminal khác:

```bash
ssh ddp-node-1
```

Sau khi prompt đã ở **node 1**, chạy:

```bash
cd ~/unsw-monitor
python3 node_monitor.py \
  --url http://172.31.31.153:8002 \
  --token-file ingest.token \
  --csv monitor_demo.csv \
  --sensor-id ddp-node-1 \
  --interval 2 \
  --loop
```

Chương trình lấy schema từ node 0, kiểm tra CSV có đủ trường, báo heartbeat, rồi gửi một flow mỗi khoảng hai giây. Model thực thi trên node 0. Sau 50 dòng nó đọc lại từ đầu vì có `--loop`; mỗi vòng có flow ID mới.

Kỳ vọng terminal node 1 in các dòng kết quả gồm `sensor_id`, `csv_row`, `flow_id`, `predicted_class`, `is_attack`, `model_score`, `detection_id`. Đây là kết quả trả về từ checkpoint trên node 0; monitor không tự gán lớp tấn công.

Để chạy một lượt hữu hạn, bỏ `--loop`, ví dụ gửi 20 dòng:

```bash
python3 node_monitor.py \
  --url http://172.31.31.153:8002 \
  --token-file ingest.token \
  --csv monitor_demo.csv \
  --sensor-id ddp-node-1 \
  --interval 1 \
  --limit 20
```

| Tham số | Ý nghĩa |
|---|---|
| `--csv` | File feature CSV nằm trên node 1 |
| `--interval 2` | Đợi khoảng 2 giây giữa các flow; model/HTTP còn có thời gian xử lý |
| `--limit 20` | Tối đa 20 dòng trong một lượt đọc; mặc định 0 là tất cả |
| `--start-row 11` | Bắt đầu từ dòng dữ liệu thứ 11, không tính header |
| `--loop` | Lặp lại CSV cho tới khi nhấn Ctrl+C |
| `--sensor-id` | Tên nguồn xuất hiện trên dashboard |

Không cần mở thêm SSH tunnel từ node 1 về node 0; API dùng IP nội bộ và token.

## 12. Laptop: xem web phản ứng theo từng flow

Mở URL tunnel đã in ở bước 8. Trang hiển thị:

- Tổng flow đã được model xử lý, số dự đoán tấn công và số Normal.
- Sensor `ddp-node-1`, trạng thái gửi CSV, thời gian heartbeat, số flow đã nhận.
- Lớp dự đoán và xác suất softmax của cả 10 lớp cho flow mới nhất.
- Đúng các feature nhận từ node 1 để bạn đối chiếu với CSV.
- Lịch sử 100 flow gần nhất. Bấm một dòng để xem chi tiết; bấm **Theo dõi mới nhất** để quay lại cập nhật tự động.
- Nút **Tải lịch sử detect CSV** xuất các kết quả tương ứng với input vừa gửi.

Dashboard mở kết nối **Server-Sent Events (SSE)** tới `GET /api/stream`. Ngay khi node 0 nhận flow từ node 1 và hoàn tất dự đoán, server đẩy kết quả/thống kê tới trình duyệt; không cần F5 và không chờ chu kỳ polling hai giây. Nhịp `--interval 2` của monitor vẫn là khoảng cách giữa các flow được phát từ CSV, không phải độ trễ cập nhật của dashboard.

Trang hiển thị LIVE khi kết nối SSE hoạt động, tự nối lại khi tunnel gián đoạn, và nhận snapshot mới nhất khi reconnect nên không tự cộng trùng số flow. Server gửi heartbeat kết nối mỗi năm giây; nếu luồng im lặng quá 16 giây, trình duyệt thử tạo lại kết nối. Khi restart server, dashboard nhận phiên mới và đặt lại thống kê RAM.

Ngoài kết quả/feature, trang có thời gian từ lần nhận flow gần nhất, danh sách cảnh báo mới nhất và bộ đếm từng lớp dự đoán của cả phiên. Bấm dòng lịch sử để xem một flow; nút Theo dõi mới nhất quay về cập nhật theo flow mới. Khi monitor ngừng gửi heartbeat quá 30 giây trong trạng thái running, trang báo mất heartbeat. Khi monitor kết thúc bình thường, nó báo đã gửi xong; Ctrl+C báo đã dừng.

Model có thể dự đoán sai, bao gồm dự đoán một mẫu Normal thành lớp tấn công. `is_attack` được tính từ **lớp model dự đoán khác Normal**, không từ nhãn thật trong CSV. Score cao không bảo đảm đúng.

## 13. File CSV và API

| Địa chỉ | Mục đích |
|---|---|
| Web: `GET /` | Dashboard chỉ xem trên laptop |
| Web: `GET /api/detections` | Snapshot 100 kết quả mới nhất, tổng đếm và trạng thái sensor |
| Web: `GET /api/stream` | Kênh realtime SSE: đẩy snapshot khi flow/heartbeat thay đổi; ping mỗi 5 giây |
| Web: `GET /api/schema` | Danh sách các feature và mapping lớp |
| Web: `GET /predictions.csv` | Tối đa 1.000 kết quả từ flow monitor thực sự đã gửi |
| Web: `GET /test-predictions.csv` | 50 dự đoán test tham khảo tính khi khởi động, độc lập với monitor |
| Web: `GET /export.csv` | Log HTTP demo cũ; không phải input cho MLP |
| Ingest: `GET /api/schema` | Schema cho monitor, yêu cầu token |
| Ingest: `GET /health` | Kiểm tra kết nối/xác thực monitor |
| Ingest: `POST /api/predict` | Nhận một flow JSON, xử lý bằng model rồi trả kết quả |
| Ingest: `POST /api/heartbeat` | Trạng thái monitor; không chạy model |

Ví dụ cấu trúc body do monitor gửi:

```json
{
  "sensor_id": "ddp-node-1",
  "source": "csv_replay",
  "flow_id": "csv-session-cycle-row",
  "flow": {"dur": 0.1, "proto": "tcp", "service": "http", "state": "FIN"}
}
```

Object `flow` trên chỉ minh họa cấu trúc, **chưa đủ trường để gửi**. Thực tế cần đủ 39 trường số và 3 trường phân loại từ schema. Monitor tự lấy schema và chọn đúng cột CSV, không cần viết tay 42 trường.

Số phải hữu hạn, không âm; trường số thiếu, rỗng hoặc sai kiểu bị từ chối. `ackdat` được chấp nhận như alias của `ackdata`. Category chưa xuất hiện trong train được mã hóa one-hot toàn 0 theo preprocessor và kết quả kèm warning.

Lỗi input trả HTTP 422 và không làm tăng bộ đếm detect. Gửi lại cùng `sensor_id` + `flow_id` + input trả lại kết quả đã có trong bộ nhớ chống trùng; dùng lại ID với input khác bị từ chối. Bộ nhớ chống trùng giữ 1.000 ID gần nhất, không tồn tại qua restart.

`predictions.csv` gồm ID detect, thời gian UTC, flow ID, lớp dự đoán, is_attack, model score, epoch, thời gian xử lý, sensor ID, nguồn CSV và JSON feature đầu vào. Khác với bản web cũ, file này phản ánh **input monitor vừa gửi**. CSV tham khảo tĩnh đã chuyển sang `test-predictions.csv`.

Muốn tải bằng curl trên laptop, đặt BASE theo **cổng tunnel thật của bạn**, ví dụ:

```bash
BASE=http://127.0.0.1:59912
curl --noproxy '*' -fsS --max-time 5 "$BASE/predictions.csv" -o predictions.csv
```

File được lưu trên laptop, tại thư mục hiện hành. Dữ liệu RAM giữ tối đa 1.000 flow; restart node 0 làm mất lịch sử, nên tải CSV trước khi dừng nếu cần giữ kết quả.

## 14. Xử lý lỗi theo từng máy

| Hiện tượng | Cách xử lý |
|---|---|
| Node 0 thiếu ensurepip hoặc python | Dùng `.venv-ddp` theo bước 4; không cài lại nếu import đã OK |
| Node 0 thiếu `preprocess.joblib` | Chuẩn bị lại bước 5; giữ preprocessor cùng bộ dữ liệu/checkpoint |
| Node 0 lỗi checkpoint | Kiểm tra theo 6.3; không dùng checkpoint có khóa state_dict hoặc kiến trúc khác |
| Node 0 cổng 8001/8002 bị chiếm | Xác định tiến trình đang dùng trước; nếu là bản cũ do bạn chạy thì dừng và chạy lại script |
| Laptop `Address already in use` | Chạy khối chọn cổng trống ở bước 8 trong Terminal macOS; cổng có thể đang được VS Code giữ |
| Laptop timeout nhưng node 0 trả web bình thường | Kiểm tra tunnel còn mở và URL trùng cổng local được in ra |
| Node 1 HTTP 401 | Kiểm tra token file đúng, copy lại từ runtime node 0; không dùng token cũ sau khi tạo mới |
| Node 1 timeout tới 8002 | Kiểm tra API node 0 đã chạy; Security Group/firewall cho TCP 8002 từ node 1 |
| Node 1 Connection refused | Kiểm tra ingest listener ở IP/cổng cấu hình và node 0 đã chạy bản mới |
| Node 1 CSV missing columns | Dùng CSV có header và đủ feature; không gửi data.npz hoặc CSV chỉ có dự đoán |
| Node 1 HTTP 422 | Đọc lỗi trường cụ thể; không thay nhãn cho feature, không gửi giá trị rỗng/âm/NaN |
| Web không có flow dù mở được | Khởi động monitor trên node 1; việc mở trang không tự tạo dự đoán |
| Web thấy mẫu tấn công bị đoán Normal hoặc ngược lại | Có thể là lỗi phân loại của checkpoint; xem input và xác suất, không ép nhãn theo CSV |
| SSH node 0 sang node 1 bị publickey | Key hiện tại có passphrase: mở bằng ssh-add theo 10.1. Nếu server chưa chấp nhận key, mới kiểm tra public key hoặc dùng SCP qua laptop |

Trên **node 0**, kiểm tra hai listener:

```bash
ss -ltnp '( sport = :8001 or sport = :8002 )'
curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:8001/api/detections
```

Trên **node 1**, kiểm tra kết nối private API mà không in token:

```bash
cd ~/unsw-monitor
python3 - <<'PYTHON'
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler
req = Request('http://172.31.31.153:8002/health', headers={
    'Authorization': 'Bearer ' + Path('ingest.token').read_text().strip()})
with build_opener(ProxyHandler({})).open(req, timeout=5) as response:
    print(response.status, response.read().decode())
PYTHON
```

Kỳ vọng HTTP 200 và status ok.

## 15. Dừng và chạy lại

1. Node 1: Ctrl+C dừng monitor; dashboard chuyển sensor sang đã dừng nếu heartbeat cuối gửi được.
2. Laptop: tải lịch sử detect CSV nếu cần giữ; Ctrl+C ở B đóng tunnel, node 0 vẫn chạy.
3. Node 0: Ctrl+C ở A dừng web/API; lịch sử RAM mất. Không xóa token nếu muốn dùng lại token trên node 1.

Lần sau trên node 0, nếu dữ liệu/checkpoint còn, chỉ chạy:

```bash
cd ~/cyberattack_detection
bash archive/distributed_training_starter/run_web.sh
```

Sau đó chạy lại monitor bước 11 trên node 1 và mở tunnel laptop nếu cần. Không cần cài môi trường hoặc train lại.

Nếu đã chạy bằng script nền, PID và log nằm tại:

| Dịch vụ | PID file | Log |
|---|---|---|
| Web/model trên node 0 | `archive/distributed_training_starter/outputs/web_runtime/web.pid` | Cùng thư mục: `web.log` |
| Monitor trên node 1 | `~/unsw-monitor/monitor.pid` | `~/unsw-monitor/monitor.log` |

Để dừng monitor nền, chạy **trên node 1**:

```bash
kill -INT "$(cat ~/unsw-monitor/monitor.pid)"
```

Lệnh Ctrl+C chỉ dừng được tiến trình đang chạy trong terminal đó; monitor nền cần gửi tín hiệu tới PID của nó.

## 16. Chạy dashboard realtime sau khi cập nhật mã

Nếu web cũ đang chạy trong terminal node 0, nhấn Ctrl+C ở đúng terminal đó rồi khởi động lại. Chỉ chạy **một** bản web để tránh Address already in use.

Trên **node 0**:

```bash
cd ~/cyberattack_detection
bash archive/distributed_training_starter/run_web.sh
```

Giữ terminal mở. Trên **node 1**, giữ monitor CSV chạy như bước 11 (hoặc dùng script triển khai bước 10). Trên **laptop**, giữ tunnel đang hoạt động và tải lại trang một lần để lấy giao diện mới; từ đó trang tự nhận kết quả qua SSE.

Nếu chưa có flow, trang sẽ chờ node 1; việc mở web không tạo dữ liệu giả. Có thể kiểm tra kênh realtime từ một terminal khác trên node 0:

```bash
curl --noproxy '*' -N --max-time 12 http://127.0.0.1:8001/api/stream
```

Đầu ra có event snapshot và event heartbeat. Nếu node 1 đang gửi CSV, có thêm snapshot mang kết quả mới. Curl có thể báo timeout sau 12 giây vì đây là kết nối mở liên tục, không phải endpoint trả xong một lần.
