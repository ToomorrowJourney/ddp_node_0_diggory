# Báo cáo LaTeX: Huấn luyện phân tán phát hiện tấn công mạng bằng PyTorch DDP trên AWS EC2

## Biên dịch

- **Overleaf**: tải cả thư mục `report/` lên, chọn *Menu → Compiler → XeLaTeX*, main document là `main.tex`.
- **Máy cá nhân** (TeX Live đầy đủ): `latexmk main.tex` (cấu hình XeLaTeX nằm trong `latexmkrc`, PDF ra `build/main.pdf`).

Template dùng XeLaTeX + font TeX Gyre Termes (giống Times) để gõ tiếng Việt trực tiếp.

## Cấu trúc

| File | Nội dung | Người phụ trách |
|---|---|---|
| `main.tex`, `preamble.tex` | Khung tài liệu, định dạng, macro | Huyền |
| `front/cover.tex` | Trang bìa | Huyền |
| `front/contribution.tex` | Bảng phân công | Cả nhóm |
| `chapters/01_introduction.tex` | Ch.1 Giới thiệu | Huyền |
| `chapters/02_background.tex` | Ch.2 Cơ sở lý thuyết | Huyền |
| `chapters/03_data_model.tex` | Ch.3 Bài toán, dữ liệu, mô hình | Hoàng |
| `chapters/04_architecture.tex` | Ch.4 Kiến trúc AWS | Châu Anh |
| `chapters/05_deployment.tex` | Ch.5 Triển khai | Thư |
| `chapters/06_experiments.tex` | Ch.6 Thực nghiệm | Hiếu |
| `chapters/07_ai_usage.tex` | Ch.7 AI Usage Declaration | Cả nhóm |
| `chapters/08_conclusion.tex` | Ch.8 Kết luận | Cả nhóm |
| `appendix/a_reproduce.tex` | Phụ lục A | Thư |
| `references.bib` | Tài liệu tham khảo | Huyền |

## Quy ước khi viết

- `\todo{...}`: phần chưa viết, in **đỏ**. Trước khi nộp: `grep -rn '\\todo' chapters front appendix` phải rỗng.
- `\kiemtra{...}`: số đã điền sẵn từ mã nguồn hoặc cấu hình mặc định, in **cam**. Đối chiếu với lần chạy thật rồi bỏ macro này.
- `\hinh[tỉ lệ]{thư mục/file.png}{Chú thích}{fig:nhan}`: chưa có file thì hiện khung "Chèn ảnh", **chép ảnh vào đúng đường dẫn là ảnh tự hiện**, không phải sửa `.tex`.
- Trích dẫn: `\cite{khoa}`, khóa khai báo trong `references.bib`.
- Tham chiếu chéo: `\ref{tab:...}`, `\ref{fig:...}`, `\eqref{eq:...}`, `\ref{lst:...}`.

## Danh sách ảnh cần chuẩn bị

| Đường dẫn trong `graphics/` | Hình | Nguồn |
|---|---|---|
| `common/hcmut_logo.png` | Logo trang bìa | Logo trường |
| `common/ring_allreduce.png` | 2.3.1 Ring All-Reduce | Tự vẽ (draw.io) |
| `aws/architecture.png` | 4.1.1 Kiến trúc | Tự vẽ (bộ icon AWS) |
| `aws/sequence.png` | 4.4.1 Luồng một bước train | Tự vẽ |
| `aws/quota.png` | 5.1.1 Quota EC2 | Service Quotas console |
| `aws/vpc.png`, `aws/security_group.png` | 5.2.1, 5.2.2 | VPC console |
| `aws/ec2_instances.png` | 5.3.1 | EC2 console |
| `aws/env_check.png` | 5.5.1 | Terminal hai node |
| `aws/ddp_running.png` | 5.6.1 | Terminal hai rank |
| `aws/billing.png` | 6.5.1 | Cost Explorer |
| `results/train_time.png` | 6.2.1 | Từ `results.json` (`train_s`) |
| `results/learning_curve.png` | 6.3.1 | Từ `history.csv` (`train_loss`, `val_loss`, `val_macro_f1`) |
| `results/confusion_matrix.png` | 6.3.2 | Từ `confusion_matrix.csv` (2 máy, seed 42) |

## Số liệu đã điền sẵn từ mã nguồn

| Giá trị | Nguồn |
|---|---|
| Phân bố lớp, 140.273 / 35.068 / 82.332 dòng | `experiments/data/audit.json` |
| Đầu vào **191** chiều, **271.434** tham số (≈ 1,09 MB float32) | `experiments/centralized/best.pt` |
| epoch 10, batch 256, lr 0,001, L2 0, kiến trúc 512-256-128-64 | mặc định trong `unsw/run.py`, `unsw/architecture.py` |
| 548 bước/epoch; ~595 MB All-Reduce mỗi node mỗi epoch (N=2) | tính từ các số trên (ước tính, code không đo lưu lượng DDP) |

## Lưu ý từ mã nguồn (đã ghi vào báo cáo)

- `--batch-size` trong chế độ `ddp` là batch **mỗi rank**, nên 2 máy × 128 = 1 máy × 256.
- Validation chạy **chỉ trên rank 0** sau mỗi epoch, rank còn lại chờ ở `barrier`. Thời gian này nằm trong `train_s` và không được song song hóa.
- Nhánh `ddp` dùng `DataLoader` ghép batch từng mẫu, kèm `torch.set_num_threads(1)`, nên GPU có thể phải chờ dữ liệu. Nên theo dõi bằng `nvidia-smi dmon` khi chạy.
- Chạy `python -m unsw.run ddp` không qua `torchrun` thì `WORLD_SIZE=1`: không bọc DDP nhưng vẫn dùng chung đường nạp dữ liệu, nên mốc 1 máy là so sánh công bằng.
- `communication_bytes` của DDP luôn `null`. Muốn có số đo lưu lượng thật phải dùng `NCCL_DEBUG=INFO`, `iftop` hoặc CloudWatch.
- One-hot giữ đủ mọi category. `docs/TECHNIQUES_AND_RUNS.md` ghi "dropping the first category" là không khớp với code.
