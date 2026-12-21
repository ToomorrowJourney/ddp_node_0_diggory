# UNSW-NB15 — Hệ thống Phân loại Xâm nhập Mạng 10 Lớp (Centralized, DDP Cloud, Federated & Realtime Web Demo)

Dự án xây dựng, đánh giá và triển khai pipeline **phân loại xâm nhập mạng đa lớp (10 lớp `attack_cat`)** trên bộ dữ liệu **UNSW-NB15** (`Normal` + 9 loại tấn công; cột nhị phân `label` bị loại hoàn toàn khỏi cả đặc trưng đầu vào lẫn mục tiêu).

Hệ thống gồm **4 thành phần chính** dùng chung bộ tiền xử lý, ánh xạ nhãn và kiến trúc mạng `unsw/`:

1. **Chuẩn bị dữ liệu & phân tích chất lượng (`unsw/data.py`, `unsw/raw.py`)**: hỗ trợ cả bộ CSV chia sẵn (`CSV Files/Training and Testing Sets/`, 194 đặc trưng) lẫn quy trình chia lại 70/10/20 không rò rỉ từ 4 file raw `UNSW-NB15_1..4.csv` (208 đặc trưng, bỏ 3 biến TTL, thêm 9 đặc trưng tỷ lệ) và lược đồ nhãn `original` (10 lớp) / `merged` (7 lớp).
2. **Baseline tập trung & Học liên kết (`unsw/`, `kaggle/`)**: PyTorch MLP (`512 → 256 → 128 → 64`), các họ mô hình cổ điển (`logistic`, `mlp` scikit-learn, `rf`, `xgboost`), PyTorch DDP qua `unsw.run`, Flower local `FedAvg` / `FedProx` trên 4 kịch bản phân chia client, cùng bộ script tái lập trên Kaggle GPU.
3. **Huấn luyện phân tán PyTorch DDP trên 2 node Cloud (`archive/distributed_training_starter/`)**: trainer chuyên biệt `src/train_baseline.py` hỗ trợ DDP gradient all-reduce, Local SGD parameter averaging, batch `shuffle` vs `stratified`, đánh giá phân tán không padding, kịch bản chạy 2 node và bộ thí nghiệm so sánh 10 cấu hình (`suite01`).
4. **Hệ thống giám sát & phát hiện xâm nhập realtime (`web_demo.py`, `web_dashboard.html`, `node_monitor.py`)**: Node 1 phát lại 42 đặc trưng thô từ CSV qua HTTP POST + Bearer token tới cổng ingest nội bộ trên Node 0; Node 0 tiền xử lý và chạy checkpoint MLP, đẩy kết quả trực tiếp tới Dashboard trên Laptop qua Server-Sent Events (SSE) và SSH tunnel.

---

## Mục lục

- [1. Bản đồ tài liệu](#1-bản-đồ-tài-liệu)
- [2. Cấu trúc thư mục](#2-cấu-trúc-thư-mục)
- [3. Yêu cầu hệ thống & Cài đặt](#3-yêu-cầu-hệ-thống--cài-đặt)
- [4. Dữ liệu, Ánh xạ nhãn & Tiền xử lý](#4-dữ-liệu-ánh-xạ-nhãn--tiền-xử-lý)
- [5. Huấn luyện tập trung, DDP & Học liên kết (`unsw/`)](#5-huấn-luyện-tập-trung-ddp--học-liên-kết-unsw)
- [6. Tái lập Baseline trên Kaggle GPU (`kaggle/`)](#6-tái-lập-baseline-trên-kaggle-gpu-kaggle)
- [7. Huấn luyện phân tán DDP 2 node Cloud](#7-huấn-luyện-phân-tán-ddp-2-node-cloud)
- [8. Tổng hợp kết quả thực nghiệm](#8-tổng-hợp-kết-quả-thực-nghiệm)
- [9. Hệ thống phát hiện Realtime & Web Dashboard](#9-hệ-thống-phát-hiện-realtime--web-dashboard)
- [10. Kiểm thử (Testing)](#10-kiểm-thử-testing)
- [11. Quy tắc so sánh & Giới hạn hiện tại](#11-quy-tắc-so-sánh--giới-hạn-hiện-tại)
- [12. Kiến trúc Cloud-Native, MQTT & Kiểm thử tải lớn (`deploy/`)](#12-kiến-trúc-cloud-native-mqtt--kiểm-thử-tải-lớn-deploy)

---

## 1. Bản đồ tài liệu

| Tài liệu | Nội dung |
|---|---|
| [baseline.md](baseline.md) | Baseline tập trung chính thức trên raw re-split 70/10/20 (XGBoost E8, `torch_mlp` 3 seed trên Kaggle T4, dấu kiểm tra SHA-256, quy tắc bắt buộc cho phần Federated Learning). |
| [archive/distributed_training_starter/report.md](archive/distributed_training_starter/report.md) | Báo cáo chi tiết thí nghiệm DDP 2 node CPU trên Cloud (`suite01`, 10 cấu hình, phân tích lỗi từng lớp, ma trận nhầm lẫn và đánh giá test). |
| [archive/distributed_training_starter/DDP_TRAINING.md](archive/distributed_training_starter/DDP_TRAINING.md) | Tài liệu kỹ thuật DDP, cơ chế chia batch rời nhau, weighted cross-entropy toàn cục và lệnh chạy chuẩn. |
| [archive/distributed_training_starter/DDP_BENCHMARK.log](archive/distributed_training_starter/DDP_BENCHMARK.log) | Nhật ký benchmark trên split CSV chính thức (`official_seed42`: `r1_a0.25`, `r2_a0.25`, `r2_a0.5`, `r2_a0.75`). |
| [archive/distributed_training_starter/command.md](archive/distributed_training_starter/command.md) | Sổ tay thao tác SSH, cài môi trường không cần `sudo`, đồng bộ `rsync`/`scp` và chạy DDP / bộ so sánh trên 2 node. |
| [archive/distributed_training_starter/web.md](archive/distributed_training_starter/web.md) | Hướng dẫn từng bước chạy Web Dashboard realtime (Node 0 API/Model, Node 1 Monitor CSV, Laptop SSH tunnel & trình duyệt). |
| [docs/REPORT_CLOUD_NATIVE_EXTENSION.tex](docs/REPORT_CLOUD_NATIVE_EXTENSION.tex) | Chương mở rộng báo cáo LaTeX (DDP 3-seed 1–4 vCPU, Cloud-Native/MQTT/Load Test 100–500u, Test Web Demo, Capacity Planning 1.000–5.000 users & danh sách thay 4 `[TODO]`; bản PDF: [REPORT_CLOUD_NATIVE_EXTENSION_standalone.pdf](docs/REPORT_CLOUD_NATIVE_EXTENSION_standalone.pdf)). |
| [docs/slides/slides_final_cloud_native.pdf](docs/slides/slides_final_cloud_native.pdf) | Bộ slide thuyết trình chính thức (18 slide chính + 6 phụ lục `B1–B6`, kèm 3 ảnh chụp chạy thật trên cụm 2 node và biểu đồ 300 DPI; nguồn: [slides_final_cloud_native.tex](docs/slides/slides_final_cloud_native.tex)). |
| [docs/SPEAKER_NOTES.md](docs/SPEAKER_NOTES.md) | Kịch bản lời thoại thuyết trình (13–14 phút + Live Demo 3 bước) và 5 câu hỏi phản biện mẫu kèm số liệu thực đo. |

---

## 2. Cấu trúc thư mục

> **Lưu ý về đường dẫn `archive/distributed_training_starter/`:** Thư mục này giữ nguyên vị trí lịch sử để tương thích trực tiếp với các test (`tests/test_web_demo.py`, `tests/web_dashboard_smoke.js`), lệnh import Python (`archive.distributed_training_starter.*`) và toàn bộ script chạy 2 node / web demo. Các file binary cũ không còn sử dụng đã được dọn sạch.

```text
.
├── README.md                                   # Tài liệu tổng thể dự án (file này)
├── baseline.md                                 # Tài liệu baseline tập trung chuẩn (raw re-split 70/10/20)
├── requirements.txt                            # Thư viện cốt lõi (numpy, pandas, scikit-learn, joblib, torch, pytest)
├── requirements-flower.txt                     # Thư viện tuỳ chọn cho Flower FL (flwr>=1.12,<2)
├── .env.example                                # Mẫu biến môi trường cho Kaggle CLI (KAGGLE_API_TOKEN)
├── .gitignore
├── NUSW-NB15_features.csv                      # Danh sách 49 tên cột chuẩn của 4 file raw UNSW-NB15_1..4.csv
│
├── CSV Files/
│   └── Training and Testing Sets/
│       ├── UNSW_NB15_training-set.csv          # Bộ CSV chính thức: 175.341 dòng (45 cột)
│       └── UNSW_NB15_testing-set.csv           # Bộ CSV chính thức: 82.332 dòng (45 cột)
│
├── dataset/
│   └── .gitkeep                                # Nơi đặt 4 file raw UNSW-NB15_1..4.csv (gitignored) khi dùng --raw-dir
│
├── unsw/                                       # Package lõi dùng chung cho toàn bộ bài toán đa lớp
│   ├── __init__.py
│   ├── labels.json                             # Ánh xạ cố định 10 lớp attack_cat (0..9)
│   ├── architecture.py                         # Định nghĩa độ rộng các tầng ẩn MLP mặc định (512, 256, 128, 64)
│   ├── data.py                                 # Preprocessor fit-only, encode/decode, scheme nhãn, class_weights, 4 kiểu partition
│   ├── raw.py                                  # Đọc/làm sạch raw CSV, phân tích trùng lặp/xung đột, group_split 70/10/20, 9 ratio features
│   ├── model.py                                # PyTorch MLP, TensorLoader (tương đương DataLoader từng batch), train_epoch, predict
│   ├── baseline.py                             # Huấn luyện classical baselines: logistic (SGD), mlp (sklearn), rf, xgboost
│   ├── federated.py                            # Flower NumPyClient + FedAvg / FedProx chạy cục bộ tuần tự (CPU)
│   ├── evaluation.py                           # Metrics đa lớp, confusion matrix, recall_ceiling (max_recall/max_accuracy), original_breakdown
│   ├── logging_utils.py                        # Ghi training.log theo từng run & tái dựng log từ artifact cũ
│   ├── run.py                                  # CLI chính: prepare | centralized | ddp | fedavg | fedprox | baseline
│   ├── centralized_suite.py                    # Chạy so sánh 5 họ model tập trung trong tiến trình riêng biệt
│   ├── suite.py                                # Chạy lưới thí nghiệm 4 partition cases × methods × seeds
│   └── compare.py                              # Tổng hợp các run đã hoàn tất thành comparison.csv và REPORT.md
│
├── kaggle/                                     # Tự động hoá chạy baseline tập trung trên Kaggle GPU
│   ├── kaggle_run.ipynb                        # Notebook prepare + train XGBoost / torch_mlp + confusion matrix + nén zip
│   ├── e8_config.json                          # Cấu hình siêu tham số XGBoost E8 (500 cây, depth 10, lr 0.1, α=0.5)
│   ├── dataset-metadata.json                   # Metadata dataset code ({user}/unsw-ids-code)
│   ├── kernel-metadata.json                    # Metadata GPU kernel private ({user}/unsw-xgb-baseline)
│   ├── run_exp.sh                              # Script Zsh đẩy code & chạy 1 kernel thí nghiệm lên Kaggle
│   └── wait_all.sh                             # Script Zsh theo dõi & tải kết quả các kernel --no-wait
│
├── experiments/
│   └── web_demo_s42/                           # Dữ liệu seed 42 (194 đặc trưng) đã chuẩn bị sẵn cho Web Demo
│       ├── data.npz                            # X/y train (140.273), val (35.068), test (82.332), ids & y_orig_*
│       ├── preprocess.joblib                   # Preprocessor fit trên tập fit split seed 42
│       ├── labels.json                         # Mapping 10 lớp
│       └── audit.json                          # Thống kê số mẫu & kiểm toán trùng lặp (8.541 dòng test trùng vector)
│
├── archive/
│   └── distributed_training_starter/           # Module DDP 2 node Cloud & Hệ thống phát hiện Realtime Web Demo
│       ├── .gitignore                          # Chặn commit /outputs/web_runtime/ingest.token
│       ├── DDP_TRAINING.md                     # Tài liệu kỹ thuật DDP
│       ├── DDP_BENCHMARK.log                   # Log benchmark official_seed42
│       ├── command.md                          # Sổ tay lệnh vận hành 2 node cloud
│       ├── report.md                           # Báo cáo thí nghiệm 10 cấu hình DDP (suite01)
│       ├── web.md                              # Hướng dẫn chi tiết triển khai Web Demo & Node 1 Monitor
│       ├── run_two_nodes.sh                    # Launcher DDP 2 node (tự chọn rank theo hostname) / đối chứng 1 tiến trình
│       ├── run_all_comparisons.sh              # Chạy tự động 10 lượt so sánh DDP/Local SGD và xuất comparison_<tag>.csv
│       ├── run_web.sh                          # Khởi động server Web (:8001) + Ingest API (:8002) và sinh token quyền 600
│       ├── web_demo.py                         # HTTP server đa luồng: Dashboard, SSE realtime, JSON inference API, CSV export
│       ├── web_dashboard.html                  # Giao diện giám sát realtime (EventSource SSE, cảnh báo, lịch sử, phân bố lớp)
│       ├── node_monitor.py                     # Agent trên Node 1 (chỉ dùng thư viện chuẩn Python) phát lại feature CSV
│       ├── start_node1_demo.py                 # Script chạy trên Node 0 để SCP/khởi chạy monitor nền trên Node 1 (hỗ trợ SSH -R)
│       ├── src/
│       │   ├── __init__.py
│       │   ├── distributed.py                  # Khởi tạo/đóng process group (Gloo/NCCL), wrap_ddp, reduce_sum, barrier
│       │   ├── logger.py                       # Rank-aware logger ghi console + file
│       │   └── train_baseline.py               # Trainer 10 lớp: DDP gradient sync, Local SGD, shuffle/stratified, đánh giá không padding
│       ├── figures/                            # 3 biểu đồ của báo cáo report.md
│       │   ├── ddp_suite01_overview.png
│       │   ├── ddp_suite01_per_class.png
│       │   └── ddp_suite01_confusion.png
│       └── outputs/
│           ├── comparison_suite01.csv          # Bảng tổng hợp 10 lượt validation của suite01
│           ├── cmp_suite01_*/                  # 10 thư mục kết quả & checkpoint best.pt (cmp_suite01_r2_stratified mặc định cho web)
│           ├── official_seed42/                # 4 lượt benchmark đầu (r1_a0.25, r2_a0.25, r2_a0.5, r2_a0.75) + heldout_test.json
│           ├── two_nodes_official_s42_a050/    # Kết quả chạy DDP 2 node có đánh giá test chính thức (82.332 mẫu)
│           └── web_runtime/
│               └── monitor_demo.csv            # 50 flow đại diện (42 cột feature thô, đã bỏ nhãn) để Node 1 phát lại
│
└── tests/
    ├── test_multiclass.py                      # Unit & smoke test cho nhãn, kiến trúc, partition, preprocessor, merged, class weights, CLI
    ├── test_raw.py                             # Test làm sạch raw CSV, chia nhóm không rò rỉ, analyze, giữ split qua scheme/feature
    ├── test_loader.py                          # Xác minh TensorLoader khớp từng batch và trọng số với PyTorch DataLoader
    ├── test_web_demo.py                        # Test HTTP API, xác thực ingest, validation, retry dedup, node_monitor, SSE realtime
    └── web_dashboard_smoke.js                  # Smoke test giao diện HTML/JS (EventSource, reconnect, watchdog) bằng Node.js
```

---

## 3. Yêu cầu hệ thống & Cài đặt

- **Python:** Khuyến nghị **Python 3.11+** (bắt buộc cho `web_demo.py` vì dùng `datetime.UTC`; các module `unsw/` chạy từ Python 3.10+).
- **Node.js (tuỳ chọn):** Dùng để chạy `tests/web_dashboard_smoke.js` (không cần `npm install`).
- **Mọi lệnh Python dưới đây đều chạy từ thư mục gốc của repository.**

### Cài đặt chuẩn (Linux / macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Cài đặt các gói tuỳ chọn

```bash
# 1) Nếu chạy baseline XGBoost
python -m pip install xgboost

# 2) Nếu chạy Học liên kết (Flower FedAvg / FedProx)
python -m pip install -r requirements-flower.txt

# 3) Nếu đẩy thí nghiệm lên Kaggle bằng CLI
python -m pip install kaggle
```

### Cài đặt PyTorch CPU-only (dùng cho máy Cloud không GPU)

```bash
python3 -m venv .venv-ddp
source .venv-ddp/bin/activate
python -m pip install numpy pandas scikit-learn joblib pytest
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

> **Lưu ý trên macOS:** Không nạp `torch` và `xgboost` trong cùng một tiến trình Python (có thể gây crash native runtime). Các lệnh CLI `unsw.run` và `unsw.centralized_suite` đã tách riêng tiến trình sẵn.

---

## 4. Dữ liệu, Ánh xạ nhãn & Tiền xử lý

### 4.1. Ánh xạ 10 lớp chuẩn (`unsw/labels.json`)

Mã hoá nhãn phân biệt hoa/thường và kiểm tra nghiêm ngặt (giá trị thiếu hoặc sai chính tả sẽ báo lỗi ngay, không bao giờ suy ra từ cột nhị phân `label`).

| Chỉ số | Tên lớp (`original`, 10 lớp) | Ánh xạ khi dùng `--label-scheme merged` (7 lớp) |
|---:|---|---|
| 0 | `Normal` | `Normal` (0) |
| 1 | `Analysis` | `Exploit-like` (1) |
| 2 | `Backdoor` | `Exploit-like` (1) |
| 3 | `DoS` | `Exploit-like` (1) |
| 4 | `Exploits` | `Exploit-like` (1) |
| 5 | `Fuzzers` | `Fuzzers` (2) |
| 6 | `Generic` | `Generic` (3) |
| 7 | `Reconnaissance` | `Reconnaissance` (4) |
| 8 | `Shellcode` | `Shellcode` (5) |
| 9 | `Worms` | `Worms` (6) |

Khi dùng `--label-scheme merged`, không có dòng nào bị xoá hay sửa nhãn gốc: nhãn gốc 10 lớp luôn được lưu kèm trong `data.npz` (`y_orig_train`, `y_orig_val`, `y_orig_test`, `orig_names`), phép chia tập giữ nguyên y hệt bản `original`, và mỗi run xuất thêm `original_breakdown.csv`.

### 4.2. Hai chế độ dữ liệu được hỗ trợ

| Thuộc tính | Chế độ 1: Bộ CSV chia sẵn (Cloud DDP & Web Demo) | Chế độ 2: Chia lại từ 4 file raw (Baseline chính thức) |
|---|---|---|
| Nguồn dữ liệu | `CSV Files/Training and Testing Sets/UNSW_NB15_{training,testing}-set.csv` (có sẵn trong repo) | `dataset/UNSW-NB15_1..4.csv` (tải từ Kaggle `mrwellsdavid/unsw-nb15`) + `NUSW-NB15_features.csv` |
| Cách chia | Giữ nguyên test CSV; tách train CSV bằng 5-fold `StratifiedGroupKFold` theo hash đặc trưng (1 fold làm validation) | Group-stratified 70/10/20 trên 41 đặc trưng gốc theo nhóm vector giống hệt (**0 vector trùng giữa 3 tập**) |
| Số dòng (seed 42) | Fit `140.273` / Val `35.068` / Test `82.332` | Fit `1.779.331` / Val `253.637` / Test `507.079` |
| Đặc trưng đầu vào | 39 cột số + 3 cột phân loại (`proto`, `state`, `service`) → **194 chiều** sau one-hot | Bỏ metadata (6 cột) + bỏ 3 cột TTL (`sttl, dttl, ct_state_ttl`) + thêm 9 đặc trưng tỷ lệ → **208 chiều** |
| Lưu ý rò rỉ | Có **8.541 dòng test** trùng vector với CSV train gốc và lệch phân phối Normal | Không rò rỉ vector giữa các tập; vẫn giữ trùng lặp trong cùng tập vì là sự kiện mạng thật |

**Dấu kiểm tra (SHA-256 16 ký tự đầu của `test_ids`) cho raw re-split chính thức:**

| Seed | Train | Val | Test | `input_dim` | SHA-256 `test_ids` |
|---:|---:|---:|---:|---:|---|
| 42 | 1.779.331 | 253.637 | 507.079 | 208 | `9d6f04c123a6ca10` |
| 43 | 1.778.175 | 252.723 | 509.149 | 208 | `0e7da2dbd50ed912` |
| 44 | 1.780.056 | 254.197 | 505.794 | 208 | `82955f63607dc8cd` |

### 4.3. Quy trình `Preprocessor` (`unsw/data.py`)

Mọi thống kê đều **chỉ fit trên tập train (fit subset)**:
1. Loại bỏ `id`, `attack_cat`, `label`; đổi tên `ackdat` → `ackdata`.
2. Đặc trưng số: điền giá trị thiếu bằng median tập train (cột toàn thiếu → 0), kiểm tra mọi giá trị hữu hạn và không âm, áp dụng `log1p`, sau đó chuẩn hoá z-score (cột độ lệch chuẩn 0 đặt thành 1).
3. Đặc trưng phân loại (`proto`, `state`, `service`): điền thiếu bằng `__MISSING__`, mã hoá one-hot **giữ toàn bộ category của tập train** (category chưa thấy ở val/test/inference được mã hoá thành vector toàn 0, không bị nhầm với category đầu tiên).
4. Không dùng PCA.

### 4.4. Lệnh chuẩn bị & phân tích dữ liệu

```bash
# Chế độ 1: Chuẩn bị từ bộ CSV có sẵn trong repo (194 đặc trưng)
python -m unsw.run prepare \
  --seed 42 --limit-per-class 0 \
  --train-csv 'CSV Files/Training and Testing Sets/UNSW_NB15_training-set.csv' \
  --test-csv 'CSV Files/Training and Testing Sets/UNSW_NB15_testing-set.csv' \
  --output experiments/data

# (Chạy thử nhanh: thêm --limit-per-class 200 — chỉ giới hạn tập train, giữ nguyên tập test, không dùng để báo cáo)

# Chế độ 2: Phân tích và chia lại 70/10/20 từ 4 file raw trong dataset/ (208 đặc trưng, chuẩn baseline.md)
python -m unsw.raw analyze --raw-dir dataset --output experiments/raw_analysis

for s in 42 43 44; do
  python -m unsw.run prepare \
    --raw-dir dataset --label-scheme original \
    --drop-features sttl,dttl,ct_state_ttl --derived-features all \
    --seed "$s" --output "experiments/data_s${s}"
done

# Tuỳ chọn scheme 7 lớp gộp trên raw:
python -m unsw.run prepare --raw-dir dataset --label-scheme merged \
  --drop-features sttl,dttl,ct_state_ttl --derived-features all \
  --seed 42 --output experiments/data_raw_merged
```

**Đầu ra của thư mục `prepare`:**
- `data.npz`: `X_train/val/test` (`float32`), `y_train/val/test`, `y_orig_train/val/test`, `orig_names`, `train_ids/val_ids/test_ids`.
- `preprocess.joblib`: đối tượng `Preprocessor` đã fit trên tập train.
- `labels.json`: ánh xạ `{tên_lớp: chỉ_số}` (các model đọc số đầu ra từ file này).
- `audit.json`: cấu hình, danh sách feature, số lượng dòng/lớp từng tập và thống kê trùng lặp.

---

## 5. Huấn luyện tập trung, DDP & Học liên kết (`unsw/`)

### 5.1. Kiến trúc, trọng số lớp và 4 kịch bản phân chia client

- **PyTorch MLP chung (`unsw/model.py`):** mặc định `input_dim → 512 → 256 → 128 → 64 → K` với ReLU (`--hidden 512 --hidden-layers 4`; mỗi tầng sau giảm một nửa, tối thiểu 2). Tối ưu bằng Adam (`--lr 0.001`), lưu checkpoint có `val_macro_f1` cao nhất. Dùng `TensorLoader` cắt trực tiếp từ tensor để đạt thứ tự batch giống hệt `DataLoader` nhưng nhanh hơn ~30% trên CPU và ~2× trên GPU.
- **Trọng số lớp toàn cục (`unsw.data.class_weights`):**
  $$w_c = \left(\frac{N}{K \cdot n_c}\right)^\alpha$$
  chuẩn hoá để tổng trọng số mẫu bằng $N$, tính một lần từ nhãn train toàn cục (`--class-weight-alpha`: `0` là tắt, `1` là cân bằng hoàn toàn). Dùng chung qua `cross_entropy(weight=...)` (PyTorch/DDP/Flower) và `sample_weight` (sklearn/XGBoost).
- **4 kịch bản phân chia client (`--case`):**
  - `equal_iid` / `unequal_iid`: kích thước client bằng nhau (chênh tối đa 1) hoặc tỷ lệ $1 : 2 : \dots : K$, phân phối nhãn gần đồng đều theo phân phối toàn cục.
  - `equal_non_iid` / `unequal_non_iid`: phân chia Dirichlet có ràng buộc dung lượng (capacity-constrained Dirichlet) theo `--alpha` (mặc định `0.5`, nhỏ hơn thì lệch nhãn mạnh hơn). Mỗi dòng train thuộc đúng 1 client; lưu chi tiết vào `clients.csv` và `partitions.npz`.

### 5.2. Các lệnh chạy chính (`unsw.run`)

```bash
# 1) PyTorch MLP tập trung (thêm --device cuda khi chạy GPU)
python -m unsw.run centralized \
  --data experiments/data/data.npz --epochs 30 --batch-size 256 \
  --class-weight-alpha 0.25 --seed 42 --output experiments/centralized

# 2) Các họ baseline cổ điển: logistic, mlp (sklearn), rf, xgboost
python -m unsw.run baseline --baseline-model logistic --data experiments/data/data.npz --epochs 30 --output experiments/logistic
python -m unsw.run baseline --baseline-model mlp      --data experiments/data/data.npz --epochs 30 --output experiments/sklearn_mlp
python -m unsw.run baseline --baseline-model rf       --data experiments/data/data.npz --n-estimators 500 --n-jobs -1 --output experiments/rf
python -m unsw.run baseline --baseline-model xgboost  --data experiments/data/data.npz \
  --n-estimators 500 --max-depth 10 --tree-lr 0.1 --class-weight-alpha 0.5 --n-jobs -1 \
  --output experiments/xgboost   # GPU: thêm --xgb-device cuda

# 3) PyTorch DDP qua unsw.run (2 worker CPU trên 1 máy; GPU dùng --device cuda)
python -m torch.distributed.run --nnodes=1 --nproc_per_node=2 \
  --master_addr=127.0.0.1 --master_port=29501 \
  -m unsw.run ddp --data experiments/data/data.npz --epochs 10 --output experiments/ddp

# Fallback 1 tiến trình CPU (dùng kiểm tra nhanh)
python -m unsw.run ddp --data experiments/data/data.npz --epochs 1 --output experiments/ddp_smoke

# 4) Học liên kết Flower cục bộ (yêu cầu requirements-flower.txt, chỉ hỗ trợ CPU)
python -m unsw.run fedavg --data experiments/data/data.npz \
  --clients 4 --case equal_iid --rounds 10 --local-epochs 1 --participation 1.0 \
  --class-weight-alpha 0.25 --output experiments/fedavg

python -m unsw.run fedprox --data experiments/data/data.npz \
  --clients 4 --case unequal_non_iid --alpha 0.5 --mu 0.01 --rounds 10 \
  --local-epochs 1 --participation 0.75 --class-weight-alpha 0.25 --output experiments/fedprox
```

### 5.3. Chạy theo bộ (Suite), tổng hợp & log

```bash
# So sánh 5 họ mô hình tập trung trên nhiều seed (mỗi mô hình chạy tiến trình riêng)
python -m unsw.centralized_suite \
  --data experiments/data/data.npz --output experiments/aligned_v1 \
  --seeds 42 43 44 --epochs 30 --batch-size 256 \
  --hidden 512 --hidden-layers 4 --lr 0.001 --l2 0 \
  --n-estimators 500 --max-depth 10 --tree-lr 0.1 --n-jobs -1

# Chạy lưới 4 partition cases × methods × seeds (DDP trong suite chạy fallback 1 tiến trình)
python -m unsw.suite --data experiments/data/data.npz --output experiments/suite \
  --seeds 42 43 44 --epochs 10 --rounds 10 --clients 4 --alpha 0.5

# Tổng hợp toàn bộ các run đã hoàn tất thành comparison.csv và REPORT.md
python -m unsw.compare experiments

# Tạo training.log (đánh dấu RECONSTRUCTED) cho các run cũ còn thiếu file log
python -m unsw.logging_utils experiments
```

### 5.4. Bảng tham số CLI chính của `unsw.run`

| Tham số | Mặc định | Áp dụng cho |
|---|---|---|
| `--data` | `experiments/data/data.npz` | Mọi phương pháp train |
| `--output` | `experiments/run` | Thư mục lưu toàn bộ artifact (nên chọn thư mục mới cho mỗi cấu hình) |
| `--seed` | `42` | Khởi tạo model, partition và phép chia `prepare` |
| `--epochs` | `10` | PyTorch MLP (`centralized`/`ddp`), sklearn MLP, SGD logistic |
| `--batch-size` | `256` | PyTorch MLP, sklearn MLP, Flower clients |
| `--hidden` / `--hidden-layers` | `512` / `4` | Cả 2 MLP (`512, 256, 128, 64`). Bản nhỏ cũ dùng `--hidden 128 --hidden-layers 2` |
| `--lr` / `--l2` | `0.001` / `0.0` | Learning rate và weight decay / L2 cho MLP và SGD logistic |
| `--class-weight-alpha` | `0.0` | Trọng số lớp toàn cục cho mọi model (baseline dùng `0.5` cho XGBoost, `0.25` cho MLP/FL) |
| `--n-estimators` / `--max-depth` | `500` / `None` (RF: 25, XGB: 10) | Random Forest và XGBoost |
| `--tree-lr` / `--xgb-device` | `0.3` / `cpu` | Shrinkage và thiết bị (`cpu`/`cuda`) riêng của XGBoost |
| `--n-jobs` | `1` | Số luồng CPU cho RF và XGBoost (`-1` = toàn bộ nhân) |
| `--device` | `cpu` | `cpu` hoặc `cuda` cho `centralized`/`ddp` (Flower cục bộ chỉ hỗ trợ `cpu`) |
| `--case`, `--clients`, `--alpha` | `equal_iid`, `4`, `0.5` | Phân chia client (`equal_iid`, `unequal_iid`, `equal_non_iid`, `unequal_non_iid`) |
| `--rounds`, `--local-epochs`, `--participation`, `--mu` | `10`, `1`, `1.0`, `0.01` | Tham số `fedavg` / `fedprox` (`mu` là hệ số proximal của FedProx) |

### 5.5. Artifact đầu ra của mỗi lượt `unsw.run`

Mỗi thư mục `--output` lưu đầy đủ: `config.json`, `labels.json`, `clients.csv`, `partitions.npz`, `history.csv`, `results.json`, `results.csv`, `per_class.csv` (có cột `max_recall` của oracle đa số), `confusion_matrix.csv`, `original_breakdown.csv` (khi có `y_orig_test`), `training.log` (append có mốc `NEW RUN`, chỉ rank 0 ghi ở DDP), và checkpoint `best.pt` (PyTorch) hoặc `baseline.joblib` + `estimator_params.json` (classical).

---

## 6. Tái lập Baseline trên Kaggle GPU (`kaggle/`)

Số liệu baseline tập trung chuẩn trong [baseline.md](baseline.md) được chạy trên Kaggle GPU T4 thông qua `kaggle/kaggle_run.ipynb`:

1. **Thiết lập xác thực Kaggle CLI** (tuỳ chọn nếu chạy bằng script):
   ```bash
   cp .env.example .env
   # Điền KAGGLE_API_TOKEN (lấy từ Kaggle -> Settings -> API) và tuỳ chọn KAGGLE_USER
   ```
2. **Đẩy và chạy thí nghiệm bằng Zsh script** (mỗi thành viên tự động đẩy lên tài khoản riêng thay cho `{user}`):
   ```bash
   # XGBoost E8 (10 lớp gốc) trên seed 42 (lặp với --seed 43, 44)
   zsh kaggle/run_exp.sh --exp e3_10class --seed 42 --config kaggle/e8_config.json --retry

   # torch_mlp (10 lớp gốc: quét α trên seed 42, chọn theo val, tự chạy tiếp seed 43/44)
   zsh kaggle/run_exp.sh --exp mlp_10class --retry

   # Nếu đẩy kèm --no-wait, theo dõi và tải kết quả sau bằng:
   zsh kaggle/wait_all.sh
   ```
3. **Chạy thủ công trên web Kaggle:** Upload `kaggle/kaggle_run.ipynb`, gắn *Input* dataset `mrwellsdavid/unsw-nb15` và gói zip code (`zip -r kaggle_code.zip unsw NUSW-NB15_features.csv -x '*/__pycache__/*'`), bật GPU T4 và đặt biến `EXPERIMENT` (`e3_10class`, `mlp_10class`, `fixed`, hoặc `fixed_10class`).

> **Lưu ý:** Các mode lịch sử `b1`, `b1_10class`, `c2b_8class` trong notebook dùng các cờ cũ (`--xgb-params`, scheme `merged3`) đã được loại bỏ khỏi `unsw/` sau khi chốt cấu hình E8 (xem [baseline.md §8.3](baseline.md#83-đã-thử-rồi-xoá-khỏi-code-2026-11-18)).

---

## 7. Huấn luyện phân tán DDP 2 node Cloud

Thư mục `archive/distributed_training_starter/` triển khai trainer chuyên biệt [src/train_baseline.py](archive/distributed_training_starter/src/train_baseline.py) để huấn luyện mô hình MLP 10 lớp của baseline trên 1 máy hoặc 2 máy Cloud.

### 7.1. Cơ chế kỹ thuật

- **Chia batch toàn cục rời nhau:** mỗi epoch tạo cùng một hoán vị quyết định từ `seed + epoch`; rank `r` xử lý lát cắt `batch[r::world_size]`. Nếu batch cuối nhỏ hơn `world_size`, trainer gộp vào batch liền trước để mọi mẫu đóng góp đúng 1 lần.
- **2 chế độ tạo batch (`--sampling`):** `shuffle` (xáo toàn bộ tập train) và `stratified` (xáo trong từng lớp và rải đều theo tỷ lệ lớp suốt epoch để lớp hiếm không bị dồn cục).
- **2 chế độ đồng bộ (`--sync-interval`):**
  - `--sync-interval 1`: DDP all-reduce gradient sau mỗi bước (`2 × S_r / W_global` để khớp weighted cross-entropy toàn cục).
  - `--sync-interval 4|8` (với `--optimizer sgd`): Local SGD dùng `net.no_sync()` cập nhật cục bộ $k$ bước rồi all-reduce SUM và lấy trung bình tham số; luôn đồng bộ cuối epoch trước khi validation.
- **Đánh giá chính xác không padding:** mỗi rank đánh giá các chỉ số rời `x[rank::world]`, cộng ma trận nhầm lẫn bằng `all_reduce(SUM)`. Rank 0 lưu checkpoint theo `val_macro_f1` cao nhất và broadcast trọng số sang các rank khác trước khi chấm `--test`.
- **Kiểm tra dữ liệu nghiêm ngặt:** mặc định yêu cầu đúng raw baseline 208 đặc trưng và SHA-256 `test_ids` của [baseline.md](baseline.md); khi chạy trên bộ CSV chính thức (194 đặc trưng), truyền thêm `--allow-other-split`.

### 7.2. Lệnh chạy nhanh (1 máy, 2 máy & trọn bộ 10 cấu hình)

**Chạy 1 máy (1 hoặc 2 tiến trình với `torchrun`):**
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 \
  -m archive.distributed_training_starter.src.train_baseline \
  --data experiments/web_demo_s42/data.npz \
  --output archive/distributed_training_starter/outputs/local_r2_stratified \
  --seed 42 --epochs 8 --global-batch-size 256 --alpha 0.25 \
  --sampling stratified --device cpu --allow-other-split --test
```

**Chạy trên 2 node Cloud** (Rank 0: `ip-172-31-31-153` / `172.31.31.153`, Rank 1: `ip-172-31-27-44` / `172.31.27.44`):
```bash
# Chạy 1 lượt DDP 2 node (chạy cùng lệnh trên cả 2 máy, script tự chọn rank theo hostname)
bash archive/distributed_training_starter/run_two_nodes.sh

# Chạy đối chứng 1 tiến trình trên Rank 0 (2 CPU threads khớp tổng ngân sách 2 rank)
DDP_SINGLE=1 DDP_THREADS=2 DDP_ALPHA=0.25 DDP_TEST=0 DDP_RUN=cmp_r1_a025 \
  bash archive/distributed_training_starter/run_two_nodes.sh

# Chạy tự động trọn bộ 10 lượt so sánh trên cả 2 máy (tạo outputs/comparison_<tag>.csv trên Rank 0)
bash archive/distributed_training_starter/run_all_comparisons.sh suite02
```

Các biến môi trường hỗ trợ bởi `run_two_nodes.sh` / `run_all_comparisons.sh`: `DDP_DATA`, `DDP_SEED`, `DDP_EPOCHS`, `DDP_ALPHA`, `DDP_BATCH`, `DDP_SAMPLING` (`shuffle`/`stratified`), `DDP_OPTIMIZER` (`adam`/`sgd`), `DDP_LR`, `DDP_SYNC_INTERVAL`, `DDP_SINGLE`, `DDP_THREADS`, `DDP_TEST`, `DDP_BASELINE_SPLIT`, `DDP_RUN`, `DDP_PORT`, `DDP_BASE_PORT`.

Chi tiết đồng bộ SSH/rsync giữa 2 node xem tại [archive/distributed_training_starter/command.md](archive/distributed_training_starter/command.md).

---

## 8. Tổng hợp kết quả thực nghiệm

### 8.1. Baseline tập trung trên Raw Re-split 70/10/20 (3 seed 42/43/44, Kaggle GPU T4, 208 đặc trưng)

Nguồn chi tiết: [baseline.md §4](baseline.md#4-kết-quả-test-trung-bình-3-cách-chia-kaggle-gpu-t4).

| Lớp (`attack_cat`) | Mẫu test/seed | XGBoost E8 (`α=0.5`) P / R / **F1** | `torch_mlp` (`α=0.25`) P / R / **F1** |
|---|---:|---|---|
| Normal | 442.891 | 0.998 / 0.993 / **0.996** ±0.000 | 0.999 / 0.990 / **0.994** ±0.000 |
| Analysis | 539 | 0.233 / 0.102 / **0.142** ±0.005 | 0.237 / 0.163 / **0.168** ±0.062 |
| Backdoor | 467 | 0.219 / 0.221 / **0.220** ±0.013 | 0.429 / 0.130 / **0.166** ±0.039 |
| DoS | 3.261 | 0.357 / 0.714 / **0.476** ±0.005 | 0.344 / 0.667 / **0.453** ±0.005 |
| Exploits | 8.908 | 0.775 / 0.639 / **0.701** ±0.007 | 0.714 / 0.631 / **0.669** ±0.009 |
| Fuzzers | 4.851 | 0.557 / 0.754 / **0.641** ±0.005 | 0.493 / 0.761 / **0.599** ±0.003 |
| Generic | 43.189 | 0.998 / 0.986 / **0.992** ±0.000 | 0.997 / 0.982 / **0.989** ±0.001 |
| Reconnaissance | 2.899 | 0.923 / 0.777 / **0.844** ±0.020 | 0.887 / 0.786 / **0.834** ±0.016 |
| Shellcode | 300 | 0.623 / 0.727 / **0.670** ±0.020 | 0.387 / 0.747 / **0.507** ±0.044 |
| Worms | 35 | 0.500 / 0.458 / **0.477** ±0.020 | 0.249 / 0.410 / **0.296** ±0.086 |
| **Macro-F1 trung bình** | — | **≈ 0.616** | **≈ 0.568** |
| Normal báo nhầm / Tấn công bỏ sót | — | 3.033 / 838 | 4.269 / 585 |

- `Analysis`, `Backdoor`, `DoS` có điểm thấp chủ yếu do 2.590 vector đặc trưng mang nhiều nhãn xung đột (recall của oracle đa số ở mức flow chỉ là Analysis 0.23, Backdoor 0.16, DoS 0.58, Exploits 0.88). Khi quy dự đoán 10 lớp về góc nhìn 7 lớp (`Exploit-like`), F1 đạt **0.904** (XGBoost) / **0.883** (MLP).

### 8.2. So sánh 10 cấu hình DDP 2 node CPU trên Cloud (`suite01`, Validation split CSV seed 42, 194 đặc trưng, 8 epoch)

Nguồn: [comparison_suite01.csv](archive/distributed_training_starter/outputs/comparison_suite01.csv) và [report.md](archive/distributed_training_starter/report.md). Nhóm hiếm gồm `Analysis`, `Backdoor`, `Shellcode`, `Worms` (< 2.000 mẫu train).

| Run (`cmp_suite01_*`) | Ranks | Thiết lập | Epoch chọn | Val Accuracy | Val Macro-F1 | Rare Macro-F1 | Wall time (s) | Trung vị mẫu/s |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `r1_a025` | 1 | Đối chứng 1 tiến trình (2 threads), Adam, α=0.25 | 8 | **80.40%** | 0.5815 | 0.3200 | 26.20 | 44.703 |
| `r2_a025` | 2 | DDP 2 node, Adam, α=0.25, batch 256 | 8 | 80.05% | 0.5746 | 0.3053 | 24.88 | 45.720 |
| `r2_a050` | 2 | DDP 2 node, Adam, α=0.50, batch 256 | 7 | 78.76% | 0.5850 | **0.3273** | 25.22 | 45.173 |
| `r2_a075` | 2 | DDP 2 node, Adam, α=0.75, batch 256 | 6 | 76.19% | 0.5454 | 0.2656 | 24.47 | 47.194 |
| `r2_b512` | 2 | DDP 2 node, Adam, α=0.25, batch 512 | 6 | 78.95% | 0.5777 | 0.3161 | 16.55 | 70.588 |
| `r2_stratified` | 2 | DDP 2 node, Adam, α=0.25, **batch phân tầng** | 8 | 80.10% | **0.5859** | 0.3259 | 25.21 | 45.341 |
| `r2_split43` | 2 | DDP 2 node, Adam, α=0.25, split seed 43 | 7 | 79.88% | 0.5674 | 0.2811 | 25.17 | 45.825 |
| `update_grad1` | 2 | DDP 2 node, SGD lr 0.01, đồng bộ gradient mỗi bước | 8 | 75.08% | 0.3653 | 0.0000 | 17.43 | 67.918 |
| `update_model4` | 2 | Local SGD lr 0.01, trung bình tham số mỗi 4 bước | 8 | 75.13% | 0.3664 | 0.0000 | 13.72 | 87.246 |
| `update_model8` | 2 | Local SGD lr 0.01, trung bình tham số mỗi 8 bước | 8 | 75.06% | 0.3643 | 0.0000 | **12.77** | **93.629** |

Biểu đồ phân tích trực quan: [Tổng quan 10 lượt](archive/distributed_training_starter/figures/ddp_suite01_overview.png) · [F1 theo lớp & bỏ sót lớp hiếm](archive/distributed_training_starter/figures/ddp_suite01_per_class.png) · [Ma trận nhầm lẫn](archive/distributed_training_starter/figures/ddp_suite01_confusion.png).

### 8.3. Kết quả Test trên CSV chính thức (82.332 mẫu)

| Cấu hình | Nguồn kết quả | Test Accuracy | Test Macro-F1 | Test Rare Macro-F1 |
|---|---|---:|---:|---:|
| Baseline 1 tiến trình, Adam, `α=0.25` | [official_seed42/r1_a0.25/heldout_test.json](archive/distributed_training_starter/outputs/official_seed42/r1_a0.25/heldout_test.json) | **71.37%** | 0.4517 | 0.1324 |
| DDP 2 node, Adam, `α=0.50` | [two_nodes_official_s42_a050/results.json](archive/distributed_training_starter/outputs/two_nodes_official_s42_a050/results.json) | 69.67% | **0.4796** | **0.1806** |

---

## 9. Hệ thống phát hiện Realtime & Web Dashboard

### 9.1. Kiến trúc luồng dữ liệu

```text
NODE 1 (172.31.27.44)
  node_monitor.py (stdlib Python) → đọc 42 feature thô từ monitor_demo.csv (đã bỏ nhãn)
           │
           │ HTTP POST + Bearer token qua mạng nội bộ (hoặc SSH -R fallback)
           ▼
NODE 0 (172.31.31.153)
  172.31.31.153:8002 (Ingest API) → preprocess.joblib (194 đặc trưng) → best.pt (MLP 10 lớp)
           │
  127.0.0.1:8001 (Web chỉ đọc) → /api/stream (SSE) + lịch sử RAM (tối đa 1.000 flow)
           │
           │ SSH local port forwarding (-L)
           ▼
LAPTOP → Trình duyệt mở web_dashboard.html (cập nhật realtime, tải CSV, xem chi tiết flow)
```

### 9.2. Khởi chạy nhanh

Dữ liệu (`experiments/web_demo_s42/`), checkpoint mặc định (`archive/distributed_training_starter/outputs/cmp_suite01_r2_stratified/best.pt`, epoch 8, 194 đặc trưng) và CSV mẫu 50 flow (`archive/distributed_training_starter/outputs/web_runtime/monitor_demo.csv`) đã có sẵn trong repo.

**1. Trên Node 0 — Khởi động Web + Ingest API:**
```bash
# Đặt WEB_PYTHON trỏ tới venv có torch/pandas/scikit-learn/joblib nếu không dùng .venv-ddp hoặc .venv-web
bash archive/distributed_training_starter/run_web.sh
```
Script tự sinh token xác thực tại `archive/distributed_training_starter/outputs/web_runtime/ingest.token` (quyền `600`, được `.gitignore` chặn commit), lắng nghe Web chỉ đọc ở `http://127.0.0.1:8001` và Ingest API ở `http://172.31.31.153:8002`.

> Nếu muốn chạy thử toàn bộ trên **1 máy cục bộ**, có thể truyền:
> ```bash
> WEB_PYTHON=.venv/bin/python WEB_INGEST_HOST=127.0.0.1 bash archive/distributed_training_starter/run_web.sh
> ```

**2. Trên Laptop — Mở SSH tunnel tới Dashboard Node 0:**
```bash
WEB_LOCAL_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])') &&
printf 'Mở trình duyệt tại: http://127.0.0.1:%s\n' "$WEB_LOCAL_PORT" &&
ssh -S none -N -o ExitOnForwardFailure=yes -L "127.0.0.1:${WEB_LOCAL_PORT}:127.0.0.1:8001" ddp-node-0
```

**3. Khởi động CSV Monitor trên Node 1:**
```bash
# Cách A (từ Node 0, tự động SCP + kiểm tra mạng / bật SSH -R + chạy nền trên Node 1):
python3 archive/distributed_training_starter/start_node1_demo.py --interval 2

# Cách B (chạy trực tiếp trên Node 1 hoặc chạy thử cục bộ trên cùng máy):
python3 archive/distributed_training_starter/node_monitor.py \
  --url http://172.31.31.153:8002 \
  --token-file archive/distributed_training_starter/outputs/web_runtime/ingest.token \
  --csv archive/distributed_training_starter/outputs/web_runtime/monitor_demo.csv \
  --sensor-id ddp-node-1 --interval 2 --loop
```

Hướng dẫn đầy đủ về SSH key, `ssh-agent`, tạo CSV mẫu mới và xử lý sự cố xem tại [archive/distributed_training_starter/web.md](archive/distributed_training_starter/web.md).

### 9.3. Danh sách HTTP API & Tính năng bảo mật

| Cổng / Giao diện | Endpoint | Mục đích |
|---|---|---|
| **Web chỉ đọc (`:8001`)** | `GET /` | Giao diện Dashboard realtime (`web_dashboard.html`) |
| | `GET /api/stream` | Luồng **Server-Sent Events (SSE)**: đẩy `snapshot` ngay khi có flow/heartbeat mới, ping `heartbeat` mỗi 5 giây |
| | `GET /api/detections` | Snapshot 100 flow gần nhất, tổng đếm, phân bố 10 lớp và trạng thái sensor |
| | `GET /api/schema` | Schema 39 trường số, 3 trường phân loại + vocab, danh sách lớp, epoch checkpoint |
| | `GET /api/example?class=<Tên>` | Lấy 1 flow mẫu hợp lệ (đã bỏ nhãn) theo lớp từ test CSV |
| | `GET /predictions.csv` | Tải tối đa 1.000 kết quả thực tế từ các flow đã nhận (có chống CSV formula injection) |
| | `GET /test-predictions.csv` | 50 dự đoán tham khảo trên tập test (tính sẵn lúc khởi động, độc lập với monitor) |
| | `GET /export.csv` | Nhật ký các request demo HTTP (`/demo/normal`, `/demo/burst`, 404) |
| **Ingest (`:8002`, Bearer token)** | `GET /health` | Kiểm tra kết nối & xác thực token từ sensor |
| | `GET /api/schema` | Lấy schema feature để `node_monitor.py` kiểm tra cột CSV |
| | `POST /api/predict` | Nhận 1 flow JSON (`flow`, `flow_id`, `sensor_id`, `source`), tiền xử lý & dự đoán |
| | `POST /api/heartbeat` | Cập nhật trạng thái sensor (`running`/`completed`/`stopped`/`error`) mà không chạy model |

**Các ràng buộc an toàn & tương thích:**
- **Xác thực:** Cổng Web (`:8001`) chặn toàn bộ `POST` (`405`); cổng Ingest (`:8002`) bắt buộc header `Authorization: Bearer <token>` (token ≥ 32 ký tự ASCII, so sánh bằng `secrets.compare_digest`).
- **Validation đầu vào:** Giới hạn body 64 KB (`413`), chỉ nhận `application/json` (`415`), từ chối `NaN`/`Infinity` (`400`), yêu cầu đủ 39 số hữu hạn không âm + 3 chuỗi phân loại (`422`), chấp nhận alias `ackdat` ↔ `ackdata`, ghi `warnings` nếu category chưa có trong train.
- **Chống trùng retry:** Lặp lại cùng `(sensor_id, flow_id)` với input giống hệt sẽ trả lại kết quả cũ mà không tăng bộ đếm; dùng lại `flow_id` với input khác bị từ chối (`422`).
- **Tương thích checkpoint:** `web_demo.py` yêu cầu checkpoint của `train_baseline.py` (chứa các khóa `model_state_dict`, `epoch`, `input_dim`, `labels` và khớp số chiều với `preprocess.joblib`), **không dùng** checkpoint của `unsw.run` (khóa `state_dict`).

---

## 10. Kiểm thử (Testing)

| File test | Phạm vi kiểm thử |
|---|---|
| [tests/test_multiclass.py](tests/test_multiclass.py) | Ánh xạ 10 lớp, kiến trúc `512-256-128-64`, 4 kiểu partition, one-hot preprocessor (category lạ → toàn 0), scheme `merged` 7 lớp, `class_weights`, và smoke test CLI cho `centralized`, `baseline` (logistic/mlp/rf/xgboost), `ddp`, `fedavg`, `fedprox`. |
| [tests/test_raw.py](tests/test_raw.py) | Làm sạch raw CSV, `group_split` không chia sẻ vector đặc trưng giữa train/val/test, `analyze` xung đột nhãn & `max_recall`, giữ nguyên split khi đổi scheme nhãn hoặc bộ đặc trưng. |
| [tests/test_loader.py](tests/test_loader.py) | Đối chiếu từng batch qua nhiều epoch và trọng số sau huấn luyện giữa `TensorLoader` và `torch.utils.data.DataLoader`. |
| [tests/test_web_demo.py](tests/test_web_demo.py) | Toàn bộ luồng HTTP của `web_demo.py` & `node_monitor.py`: dự đoán thay đổi theo input, schema/example không lộ nhãn, validation `422/400/413/415`, xác thực `401/405`, CSV export & chống formula injection, concurrent requests, retry dedup, SSE realtime fan-out & reconnect. |
| [tests/web_dashboard_smoke.js](tests/web_dashboard_smoke.js) | Smoke test DOM & `EventSource` cho `web_dashboard.html` (cập nhật live, cảnh báo, ghim dòng lịch sử, reconnect, reset khi restart server, watchdog 16 giây). |

**Chạy toàn bộ kiểm thử:**
```bash
# Python tests (khuyến nghị dùng pytest trong .venv; test Flower/XGBoost tự skip nếu chưa cài)
python -m pytest tests -v

# Hoặc chạy bằng unittest chuẩn của Python
python -m unittest discover -s tests -v

# Smoke test giao diện Web Dashboard (yêu cầu Node.js)
node tests/web_dashboard_smoke.js
```

---

## 11. Quy tắc so sánh & Giới hạn hiện tại

1. **Quy tắc bắt buộc cho nhánh Federated Learning** (chi tiết tại [baseline.md §7](baseline.md#7-quy-tắc-cho-phần-federated)):
   - Dùng đúng `data.npz` từ raw re-split 70/10/20 (seed 42/43/44, kiểm tra khớp SHA-256 `test_ids`), chia client bằng `unsw.data.partition` chỉ trên `y_train`.
   - Dùng chung kiến trúc `unsw.model.model` (`512-256-128-64`), Adam `lr=1e-3`, batch 256, và trọng số lớp toàn cục `--class-weight-alpha 0.25`.
   - Chọn siêu tham số và số round hoàn toàn trên validation; báo cáo test theo từng lớp (`per_class.csv`), so với mốc `torch_mlp` (trần centralized là XGBoost E8).
2. **Không so sánh chéo hai bộ chia dữ liệu:** Kết quả trên bộ CSV chính thức (194 đặc trưng, 8.541 vector trùng giữa train/test, phân phối Normal lệch) không được so sánh trực tiếp với bộ raw re-split (208 đặc trưng, 0 vector trùng).
3. **Runner Flower hiện tại:** `unsw/federated.py` chạy mô phỏng các client tuần tự trong 1 tiến trình trên CPU (sử dụng API `flwr.server.strategy` của Flower 1.x; không hỗ trợ `--device cuda` hay triển khai đa máy qua mạng). `communication_bytes` ước lượng tổng dung lượng mảng tham số chưa nén gửi/nhận.
4. **Phạm vi Web Demo:** `node_monitor.py` thực hiện **CSV feature replay** (qua HTTP hoặc MQTT) để kiểm thử và trình diễn pipeline suy luận realtime End-to-End, không phải bộ bắt gói tin mạng trực tiếp (`pcap`/NIC sniffing). Ở chế độ chạy cục bộ mặc định (không đặt `REDIS_URL`), lịch sử lưu trên RAM (tối đa 1.000 flow); ở chế độ cụm Cloud-Native (`deploy/`), toàn bộ trạng thái dùng chung và sự kiện SSE được chuyển sang Redis.

---

## 12. Kiến trúc Cloud-Native, MQTT & Kiểm thử tải lớn (`deploy/`)

Thư mục `deploy/` đóng gói phiên bản mở rộng Cloud-Native của hệ thống phát hiện xâm nhập trên **2 máy ảo AWS EC2 `m7i-flex.large`** (`ddp-node-0`: `172.31.31.153`, `ddp-node-1`: `172.31.27.44`) mà vẫn giữ 100% tương thích ngược với chế độ chạy đơn máy và bộ kiểm thử cũ (`42 passed` trên `pytest tests -v` + `node tests/web_dashboard_smoke.js`).

### 12.1. Thành phần triển khai (8 container trên 2 nút)

- **Node 0 (`deploy/docker-compose.node0.yml` — 6 container):**
    - `ids-redis` (`redis:7-alpine`, `:6379`): lưu trạng thái chia sẻ (`ids:detections`, `ids:counts`, `ids:sensors`, `ids:dedup`) và kênh Pub/Sub `ids:events` đồng bộ SSE tới mọi replica.
    - `ids-mosquitto` (`eclipse-mosquitto:2`, `:1883`) + `ids-mqtt-bridge` (`archive/distributed_training_starter/mqtt_bridge.py`): nhận bản tin JSON từ cảm biến (`node_monitor.py --transport mqtt --mqtt-host 172.31.31.153`) trên topic `ids/flows` và chuyển tiếp `POST /api/predict` (kèm Bearer token) sang Nginx LB.
    - `nginx-lb` (`nginx:1.27-alpine`, `:8001` Web/SSE/Import & `:8002` Ingest): cân bằng tải `least_conn`, tắt buffering cho `GET /api/stream`, chuyển nóng giữa 1 replica và 4 replica bằng `bash deploy/switch_nginx.sh <single|cluster>`.
    - `ids-api-0a`, `ids-api-0b` (`deploy/Dockerfile.ids`, PyTorch CPU-only, `OMP_NUM_THREADS=1`): 2 replica stateless gắn header `X-Served-By: node0-a/b`, hỗ trợ `POST /api/dataset/import` (suy luận batch CSV tối đa 5 MB / 5.000 dòng, bật trên `:8001` trong cụm Docker qua `ALLOW_WEB_IMPORT=1` mà không lộ Bearer token).
- **Node 1 (`deploy/docker-compose.node1.yml` — 2 container):** `ids-api-1a`, `ids-api-1b` (`X-Served-By: node1-a/b`) kết nối về cùng Redis trên Node 0.

### 12.2. Lệnh vận hành nhanh

```bash
# 1) Khởi chạy cụm 2 node (chế độ cluster 4 replicas)
bash deploy/switch_nginx.sh cluster
docker compose -f deploy/docker-compose.node0.yml up -d --build   # Trên Node 0
docker compose -f deploy/docker-compose.node1.yml up -d --build   # Trên Node 1

# 2) Gửi luồng cảm biến qua MQTT Broker (trên Node 1 hoặc máy trong VPC)
python3 archive/distributed_training_starter/node_monitor.py \
    --transport mqtt --mqtt-host 172.31.31.153 --mqtt-port 1883 --mqtt-topic ids/flows \
    --csv archive/distributed_training_starter/outputs/web_runtime/monitor_demo.csv \
    --sensor-id ddp-node-1 --interval 1 --loop

# 3) Chạy kiểm thử tải Locust 100/300/500 users (70% predict / 20% detections / 10% schema)
bash deploy/run_loadtest.sh single    # Sau khi switch_nginx.sh single trên Node 0
bash deploy/run_loadtest.sh cluster   # Sau khi switch_nginx.sh cluster trên Node 0

# 4) Chạy đo DDP 3-seed scaling (seeds 42/43/44, 1–4 vCPU) & vẽ lại biểu đồ
bash archive/distributed_training_starter/run_multiseed_scaling.sh
.venv-ddp/bin/python deploy/plot_results.py
```

### 12.3. Tóm tắt kết quả thực đo

- **Load Test Locust (`SINGLE` 1 replica vs `CLUSTER` 4 replicas trên 2 EC2, tổng 82.772 requests, 0,00% lỗi):**
    - `100 users`: `146,41 → 276,69 RPS` (**1,89×**), p95 `860 → 410 ms` (**-52,3%**).
    - `300 users`: `141,72 → 274,74 RPS` (**1,94×**), p95 `2.900 → 1.800 ms` (**-37,9%**).
    - `500 users`: `139,38 → 271,21 RPS` (**1,95×**, hiệu suất 97,5% theo số nút EC2), p95 `5.100 → 3.100 ms` (**-39,2%**).
    - Biểu đồ so sánh: [deploy/loadtest_results/loadtest_single_vs_cluster.png](deploy/loadtest_results/loadtest_single_vs_cluster.png).
- **DDP 3-seed scaling (`seeds 42, 43, 44`, `α=0.25`, `batch=256`, `8 epochs`, 1–4 vCPU):**
    - Thời gian ổn định quanh `28,36 ± 0,26 s` (`r1_t1`, 1 vCPU) đến `28,51 ± 0,56 s` (`r2_t2`, 4 vCPU, speedup **`1,00 ± 0,01×`**), Val Macro-F1 tương đương (`0,5720 ± 0,0083` vs `0,5702 ± 0,0039`). Kết quả làm nổi bật đối lập giữa **communication-bound DDP (1,00×)** và **stateless horizontal serving (1,95×)** trên cùng phần cứng.
    - Bảng & biểu đồ: [multiseed_scaling_summary.csv](archive/distributed_training_starter/outputs/multiseed_scaling_summary.csv) · [ddp_multiseed_scaling.png](archive/distributed_training_starter/figures/ddp_multiseed_scaling.png).
- **Chấm test chính thức checkpoint Web Demo (`cmp_suite01_r2_stratified/best.pt`, 82.332 mẫu, `eval_checkpoint.py`):** Accuracy **`71,42%`**, Macro-F1 **`0,4576`**, Rare Macro-F1 **`0,1412`** (`0,42 s` trên CPU; chi tiết tại [heldout_test.json](archive/distributed_training_starter/outputs/cmp_suite01_r2_stratified/heldout_test.json)).
