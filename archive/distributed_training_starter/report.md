# Huấn luyện mô hình phát hiện xâm nhập UNSW-NB15 trên hai node cloud

## Tóm tắt

Thí nghiệm chuyển mô hình MLP phân loại 10 lớp của baseline tập trung sang PyTorch DistributedDataParallel (DDP) trên hai máy cloud dùng CPU. Trên cùng tập validation và cùng cấu hình Adam, DDP giảm thời gian từ **26,20 xuống 24,88 giây** (khoảng **5,1%**), trong khi macro-F1 giảm từ **0,5815 xuống 0,5746**. Trong 10 lượt so sánh, DDP dùng batch phân tầng đạt macro-F1 cao nhất (**0,5859**). Local SGD giảm thời gian trong nhóm SGD, nhưng cả ba cấu hình SGD đều có macro-F1 nhóm hiếm bằng **0**.

Các số liệu cloud được đo trên split CSV có sẵn. Baseline gốc dùng một split khác được tạo từ toàn bộ dữ liệu raw. So sánh tác động của DDP trong báo cáo lấy lượt **một tiến trình trên cùng split CSV** làm đối chứng.

## 1. Baseline tập trung

UNSW-NB15 được phân loại theo `attack_cat`, gồm Normal và chín loại tấn công. Baseline gốc sử dụng 2.540.047 dòng từ bốn tập tin raw, chia train/validation/test theo tỷ lệ 70/10/20. Các bản ghi có vector đặc trưng gốc giống nhau được đưa vào cùng một tập. Tiền xử lý được fit trên train. Sau khi bỏ metadata IP, cổng, thời gian và ba biến TTL, thêm chín đặc trưng tỷ lệ và mã hóa one-hot, đầu vào có 208 chiều. [Tài liệu baseline gốc](../../baseline.md)

| Mô hình tập trung | Thiết lập | Macro-F1 test |
|---|---|---:|
| XGBoost E8 | 500 cây, depth 10, learning rate 0,1, trọng số lớp α = 0,50 | ≈ 0,616 |
| `torch_mlp` | 512–256–128–64, ReLU, Adam learning rate 0,001, batch 256, tối đa 30 epoch, α = 0,25 | ≈ 0,568 |

Hai giá trị macro-F1 trên được tính từ F1 từng lớp đã làm tròn và đã lấy trung bình qua ba split raw. XGBoost E8 là mô hình cây tham chiếu của baseline. MLP tập trung là mẫu kiến trúc cho DDP, do đó có thể giữ nguyên mạng và optimizer trong phép đối chứng về số node. [Kết quả baseline gốc](../../baseline.md#4-kết-quả-test-trung-bình-3-cách-chia-kaggle-gpu-t4)

## 2. Thiết lập dữ liệu và hai node cloud

| Thành phần | Thiết lập |
|---|---|
| Rank 0 | `172.31.31.153`, một tiến trình, điều phối rendezvous và ghi kết quả |
| Rank 1 | `172.31.27.44`, một tiến trình, cùng huấn luyện và đánh giá |
| Giao tiếp | PyTorch 2.15.0+cpu, backend Gloo qua mạng riêng |
| Dữ liệu cloud chính | CSV train/test có sẵn, split seed 42, 140.273 mẫu train, 35.068 validation, 82.332 test, 194 đặc trưng |
| Đối chứng một tiến trình | Chạy trên rank 0 với hai CPU thread |
| Lượt hai node | Một CPU thread mỗi rank, hai thread tổng cộng |
| Ngân sách | 8 epoch, batch toàn cục 256, trừ lượt kiểm tra batch 512 |

Từ CSV train, `StratifiedGroupKFold` tạo train và validation, dùng nhóm theo hash của vector đặc trưng để giữ các dòng giống nhau trong cùng một tập. Test giữ nguyên CSV chính thức. Kiểm toán ghi nhận **8.541 dòng test trùng vector với CSV train ban đầu**, trước khi tách validation. Do đó các điểm trên split CSV cần được đọc trong phạm vi bộ chia này. Mỗi node đọc cùng bộ dữ liệu đã tiền xử lý và chỉ chuyển các mẫu thuộc phần mình vào vòng huấn luyện. [Chuẩn bị dữ liệu](../../unsw/data.py) · [Lệnh chạy](command.md)

## 3. Phương pháp phân tán

1. **Chia batch.** Mỗi epoch dùng cùng một thứ tự mẫu trên hai rank. Mỗi rank lấy một lát cắt rời nhau của batch toàn cục. Mỗi dòng train được dùng một lần trong epoch. Nếu batch cuối nhỏ hơn số rank, trainer gộp batch đó vào batch liền trước. Chế độ batch phân tầng rải các mẫu của từng lớp qua epoch theo tỷ lệ gốc, có xáo trộn trong từng lớp.
2. **DDP đồng bộ gradient.** Mỗi rank tính forward và backward trên phần dữ liệu của mình. DDP all-reduce gradient trong backward, rồi mỗi rank tự cập nhật cùng mô hình. Với weighted cross-entropy, tổng loss trên rank được nhân số rank và chia cho tổng trọng số của batch toàn cục để kết quả sau khi DDP lấy trung bình tương ứng với loss toàn cục. Mỗi rank tự tính mẫu số từ nhãn train và thứ tự batch chung.
3. **Local SGD cập nhật cục bộ.** Hai rank dùng SGD không momentum với learning rate 0,01, cập nhật riêng trong 4 hoặc 8 bước rồi all-reduce để lấy trung bình trọng số. Trainer đồng bộ trước validation kể cả khi còn một nhóm bước lẻ. Lượt SGD đồng bộ gradient mỗi bước dùng cùng optimizer và learning rate để đối chứng.
4. **Đánh giá.** Hai rank đánh giá các mẫu rời nhau và dùng all-reduce SUM để cộng ma trận nhầm lẫn. Rank 0 lưu checkpoint có macro-F1 validation cao nhất. Khi đánh giá test, rank 0 nạp checkpoint rồi broadcast trọng số cho rank 1. Log chia riêng thời gian train và validation theo epoch.

[Mã trainer](src/train_baseline.py) · [Script thí nghiệm](run_all_comparisons.sh)

### 3.1. Chia dữ liệu từ tập nguồn đến từng rank

Có hai cấp chia dữ liệu. Khi tiền xử lý, code chia dữ liệu thành train, validation và test theo mục 2. Khi chạy DDP, hai rank cùng đọc các mảng đã chuẩn bị trong `data.npz` và dùng chung ánh xạ nhãn từ `labels.json`. Mỗi rank giữ bản sao dữ liệu trên máy của mình. Việc chia giữa hai rank xảy ra trong vòng lặp huấn luyện qua các chỉ số mẫu.

Mỗi epoch, hai rank tạo cùng một hoán vị chỉ số bằng seed `seed + epoch`. Hoán vị được cắt thành batch toàn cục. Trong từng batch, rank `r` lấy `batch[r::world_size]`. Ví dụ:

| Batch toàn cục theo thứ tự đã xáo | Vị trí rank lấy | Mẫu được xử lý |
|---|---|---|
| A, B, C, D, E, F, G, H | Rank 0 lấy 0, 2, 4, 6 | A, C, E, G |
| A, B, C, D, E, F, G, H | Rank 1 lấy 1, 3, 5, 7 | B, D, F, H |

Với 140.273 mẫu train và batch toàn cục 256, split seed 42 có **547 batch đầy đủ và một batch cuối 241 mẫu** mỗi epoch. Mỗi rank xử lý 128 mẫu ở batch đầy đủ. Batch cuối có 121 mẫu ở rank 0 và 120 mẫu ở rank 1. Tổng cộng rank 0 xử lý **70.137 mẫu** và rank 1 xử lý **70.136 mẫu** mỗi epoch. Thành phần mẫu cụ thể đổi theo hoán vị của từng epoch. Nếu một split khác có batch cuối nhỏ hơn số rank, trainer gộp phần dư vào batch trước để vẫn giữ mọi mẫu và mọi rank đều thực hiện đủ các bước.

| Chế độ tạo batch | Cách thực hiện |
|---|---|
| `shuffle` | Tạo một hoán vị đồng đều cho toàn bộ mẫu train. |
| `stratified` | Xáo thứ tự các mẫu bên trong từng lớp, gán vị trí gần cách đều cho từng lớp với một độ dịch ngẫu nhiên, rồi trộn lại theo vị trí. Lớp hiếm xuất hiện rải hơn trong epoch và số mẫu từng lớp giữ nguyên. |

Trên validation và test, rank 0 lấy chỉ số chẵn, rank 1 lấy chỉ số lẻ trực tiếp từ tập tương ứng, sau đó mỗi rank dự đoán theo batch đánh giá. Không có mẫu đệm hoặc mẫu lặp giữa các rank. Ma trận nhầm lẫn được cộng theo số đếm nguyên trước khi tính precision, recall, F1 và các tỷ lệ. [Mã chia batch và đánh giá](src/train_baseline.py)

### 3.2. Khởi tạo, tính loss và đồng bộ

- **Khởi tạo.** Launcher chọn rank theo hostname, đặt địa chỉ rendezvous về rank 0 và tạo một worker trên mỗi node. Trainer khởi tạo mạng với cùng seed rồi bọc bằng DDP. CPU dùng Gloo. Trainer cũng hỗ trợ NCCL khi chọn CUDA và có thiết bị phù hợp. Có barrier quanh vòng huấn luyện để đồng bộ ranh giới đo thời gian.
- **Trọng số lớp.** Trainer tính trọng số từ tần suất lớp trong train, với trọng số tỷ lệ nghịch với tần suất lũy thừa α và tổng trọng số mẫu được chuẩn hóa về số mẫu train. Các lượt thử α = 0,25, 0,50 và 0,75. Tăng α làm lớp hiếm có ảnh hưởng lớn hơn trong loss.
- **Gradient all-reduce.** Gọi tổng weighted loss cục bộ là `S_r` và tổng trọng số của batch toàn cục là `W`. Với hai rank, mỗi rank backward trên `2 × S_r / W`. DDP lấy trung bình gradient hai rank, tương ứng với gradient của `(S_0 + S_1) / W`. Hai rank có cùng thứ tự và nhãn train nên tính được `W` mà không cần một phép all-reduce loss riêng ở mỗi bước.
- **Trung bình tham số.** Chế độ Local SGD dùng `no_sync()` trong forward/backward để hoãn đồng bộ gradient. Sau 4 hoặc 8 bước cục bộ, trainer gom tham số thành một vector, all-reduce SUM rồi chia cho số rank. Hai rank dùng bộ trọng số trung bình để tiếp tục. Trainer đồng bộ cả ở cuối epoch trước khi đánh giá. Lượt đối chứng SGD đặt khoảng đồng bộ bằng 1 và dùng gradient all-reduce mỗi bước.
- **Chỉ số và checkpoint.** Cuối epoch, hai rank cộng tổng loss và số dự đoán đúng trong train. Validation và test cộng ma trận nhầm lẫn. Rank 0 chọn checkpoint theo validation macro-F1 cao nhất, sau đó broadcast trọng số checkpoint cho rank 1 nếu bật test.

### 3.3. Công cụ chạy và đầu ra

| Thành phần | Phần đã triển khai |
|---|---|
| [Trainer multiclass](src/train_baseline.py) | Nạp split, kiểm tra ánh xạ 10 lớp, chọn seed, batch, α, cách tạo batch, optimizer, learning rate, khoảng đồng bộ và tùy chọn test. Mặc định yêu cầu split raw đúng fingerprint và cấu hình baseline. Các lượt CSV bật `--allow-other-split`. |
| [Hỗ trợ DDP](src/distributed.py) | Khởi tạo process group, chọn Gloo hoặc NCCL, bọc mô hình, cung cấp barrier và all-reduce SUM, giải phóng process group khi kết thúc. |
| [Launcher hai node](run_two_nodes.sh) | Tự chọn rank và môi trường Python theo hostname, kiểm tra import và đường dẫn dữ liệu, rồi chạy `torch.distributed.run`. Cũng có chế độ một tiến trình để làm đối chứng. |
| [Script chạy cả bộ](run_all_comparisons.sh) | Chuẩn bị split seed 42 và 43 khi thiếu, chạy tuần tự 10 lượt validation, cấp cổng rendezvous riêng cho từng lượt DDP và tổng hợp kết quả thành CSV trên rank 0. |
| [Hướng dẫn thao tác](command.md) | Cài môi trường CPU không cần sudo, đồng bộ dữ liệu và mã qua SSH, chạy thử import, khởi chạy và xem kết quả. |

Mỗi lượt ghi `training.log`, `history.csv`, `validation_classes.jsonl`, `best.pt`, `results.json`, `validation_per_class.csv` và `validation_confusion.csv` trên rank 0. Khi bật test, trainer ghi thêm `test_per_class.csv` và `test_confusion.csv`. Báo cáo từng lớp gồm support, precision, recall, F1, false positives, false negatives và nhãn dự đoán sai thường gặp nhất. `history.csv` ghi thời gian train, thời gian validation và throughput theo epoch. Suite01 tập hợp chất lượng và thời gian vào `comparison_suite01.csv`.

## 4. Kết quả validation trên cloud

Macro-F1 nhóm hiếm là trung bình F1 của Analysis, Backdoor, Shellcode và Worms, mỗi lớp có dưới 2.000 mẫu train ở split seed 42. Thời gian trong bảng là wall time của vòng train, gồm validation và checkpoint, sau khi thiết lập tiến trình và nạp dữ liệu. Throughput là trung vị số mẫu train mỗi giây qua các epoch.

| Cấu hình | Epoch chọn | Accuracy | Macro-F1 | F1 nhóm hiếm | Wall time (s) | Mẫu/s |
|---|---:|---:|---:|---:|---:|---:|
| Baseline một tiến trình, Adam, α = 0,25 | 8 | **80,40%** | 0,5815 | 0,3200 | 26,20 | 44.703 |
| DDP, Adam, α = 0,25 | 8 | 80,05% | 0,5746 | 0,3053 | 24,88 | 45.720 |
| DDP, Adam, α = 0,50 | 7 | 78,76% | 0,5850 | **0,3273** | 25,22 | 45.173 |
| DDP, Adam, α = 0,75 | 6 | 76,19% | 0,5454 | 0,2656 | 24,47 | 47.194 |
| DDP, Adam, batch 512 | 6 | 78,95% | 0,5777 | 0,3161 | 16,55 | 70.588 |
| DDP, Adam, batch phân tầng | 8 | 80,10% | **0,5859** | 0,3259 | 25,21 | 45.341 |
| DDP, Adam, split seed 43 | 7 | 79,88% | 0,5674 | 0,2811 | 25,17 | 45.825 |
| SGD, đồng bộ gradient mỗi bước | 8 | 75,08% | 0,3653 | 0,0000 | 17,43 | 67.918 |
| Local SGD, trung bình trọng số mỗi 4 bước | 8 | 75,13% | 0,3664 | 0,0000 | 13,72 | 87.246 |
| Local SGD, trung bình trọng số mỗi 8 bước | 8 | 75,06% | 0,3643 | 0,0000 | **12,77** | **93.629** |

Nguồn số liệu: [CSV tổng hợp suite01](outputs/comparison_suite01.csv).

![Tổng quan chất lượng và thời gian của 10 lượt](figures/ddp_suite01_overview.png)

- **Tác động của số node.** Lượt DDP α = 0,25 có cùng split, batch, optimizer và số epoch với đối chứng. Wall time giảm khoảng 5,1%, tương ứng tốc độ gấp 1,05 lần, còn macro-F1 giảm khoảng 0,0069.
- **Tác động của batch.** Batch 512 giảm wall time khoảng 33,5% so với DDP batch 256 ở cùng α. Mỗi epoch có ít bước cập nhật hơn. Batch phân tầng ở batch 256 đạt macro-F1 cao hơn đối chứng một tiến trình khoảng 0,0044, trong khi accuracy thấp hơn khoảng 0,30 điểm phần trăm.
- **Tác động của α và split.** α = 0,50 đạt F1 nhóm hiếm cao nhất, đi kèm accuracy thấp hơn. Ở α = 0,75, cả macro-F1 toàn bộ và nhóm hiếm đều giảm so với hai mức thấp hơn. Lượt seed 43 đổi cả nhóm mẫu train/validation và seed huấn luyện, vì vậy mức chênh phản ánh độ nhạy tổng hợp của hai thay đổi.
- **Tần suất đồng bộ.** Trong nhóm SGD, Local SGD 8 bước giảm wall time khoảng 26,8% so với đồng bộ gradient mỗi bước. Cả ba lượt SGD đều có F1 nhóm hiếm bằng 0 với cấu hình và số epoch đã thử.

## 5. Phân tích lỗi theo lớp

![F1 theo lớp và số mẫu lớp hiếm bị bỏ sót](figures/ddp_suite01_per_class.png)

![Ma trận nhầm lẫn của baseline và hai cấu hình DDP](figures/ddp_suite01_confusion.png)

Các hàng của ma trận là lớp thật, các cột là lớp dự đoán. Từng ô có tỷ lệ trong lớp thật và số đếm. So với baseline một tiến trình, batch phân tầng giảm số Shellcode bị bỏ sót từ **50 xuống 33 trên 227 mẫu**, đồng thời tăng dự đoán nhầm thành Shellcode từ **168 lên 240**. Với Worms, cả hai bỏ sót **21 trên 26 mẫu**, còn số dự đoán nhầm thành Worms giảm từ **11 xuống 3**. Analysis và Backdoor thường bị nhầm thành DoS. Số mẫu Analysis bị dự đoán thành DoS tăng từ **180 lên 227 trên 400 mẫu** ở batch phân tầng.

Nguồn số liệu: [Baseline theo lớp](outputs/cmp_suite01_r1_a025/validation_per_class.csv) · [Batch phân tầng theo lớp](outputs/cmp_suite01_r2_stratified/validation_per_class.csv).

## 6. Kết quả test đã ghi nhận trên split CSV

Hai kết quả dưới đây dùng cùng test CSV, 82.332 mẫu. Lượt baseline dùng checkpoint một tiến trình của benchmark trước. Lượt DDP chạy trên hai node cloud với α = 0,50. Vì α khác nhau, bảng này đo kết quả của hai cấu hình hoàn chỉnh.

| Cấu hình | Test accuracy | Test macro-F1 | Test F1 nhóm hiếm |
|---|---:|---:|---:|
| Baseline một tiến trình, α = 0,25 | **71,37%** | 0,4517 | 0,1324 |
| DDP hai node, α = 0,50 | 69,67% | **0,4796** | **0,1806** |

DDP α = 0,50 tăng test macro-F1 khoảng **0,0279** và F1 nhóm hiếm khoảng **0,0482**, với accuracy giảm **1,70 điểm phần trăm**. Batch phân tầng mới có số liệu validation trong suite01. [Test baseline](outputs/official_seed42/r1_a0.25/heldout_test.json) · [Test hai node](outputs/two_nodes_official_s42_a050/results.json)

## 7. Kết luận và giới hạn

DDP hai node chạy được MLP tập trung trên cloud và giảm wall time khoảng 5% ở cấu hình đối chứng. Batch phân tầng có macro-F1 validation cao nhất trong các lượt đã chạy. Batch 512 có throughput cao nhất trong nhóm Adam. Local SGD là lựa chọn nhanh hơn trong các lượt dùng SGD, nhưng F1 nhóm hiếm bằng 0 khiến cấu hình SGD hiện tại chưa đáp ứng mục tiêu nhận diện lớp hiếm.

Mỗi cấu hình có một số đo thời gian, trong điều kiện tải và mạng của lượt chạy đó. Split CSV có dòng trùng giữa hai CSV nguồn và khác về tập mẫu, số đặc trưng và ngân sách epoch so với baseline raw. Để xác nhận mức cải thiện trên baseline gốc, cần chạy đối chứng và DDP trên cùng split raw, lặp seed 42/43/44 và đo lại thời gian nhiều lần. [Hướng dẫn tái lập](command.md)
