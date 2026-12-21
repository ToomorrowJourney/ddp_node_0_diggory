# Dàn ý Slide Thuyết trình & Bộ Câu hỏi Phản biện (CO3141 — Điện toán Đám mây)

**Đề tài:** Huấn luyện phân tán mô hình phát hiện tấn công mạng UNSW-NB15 bằng PyTorch DDP và mở rộng hệ thống Cloud-Native trên AWS EC2  
**Nhóm thực hiện:** Nhóm 15 — Lớp L01 (ĐH Bách Khoa TP.HCM, HK1 2026–2027)  
**Thời lượng đề xuất:** 12–14 phút trình bày + 3 phút Live Demo trực tiếp trên cụm 2 nút EC2  
**Repository:** `https://github.com/ToomorrowJourney/ddp_node_0_diggory`

---

## Phần 1 — Dàn ý chi tiết 14 Slide

### Slide 1: Trang bìa (Title Slide)
- **Tiêu đề:** Huấn luyện phân tán PyTorch DDP & Hệ thống Phát hiện Tấn công Mạng Cloud-Native trên AWS EC2.
- **Thông tin:** Môn Điện toán Đám mây (CO3141), GVHD: TS. Nguyễn Quang Hùng, danh sách 5 thành viên Nhóm 15.
- **Điểm nhấn trực quan:** Badge kiến trúc nhỏ: `AWS EC2 (2× m7i-flex.large)` · `PyTorch DDP (Gloo)` · `Docker + Nginx + Redis + MQTT` · `UNSW-NB15 (10 lớp)`.

### Slide 2: Bối cảnh, Bài toán & Câu hỏi nghiên cứu
- **Vấn đề thực tế:** Lưu lượng mạng lớn và đa dạng tấn công đòi hỏi hệ thống IDS vừa **huấn luyện lặp nhanh** vừa **phục vụ suy luận thời gian thực chịu tải cao**.
- **Bài toán phân loại 10 lớp (`attack_cat`)** trên UNSW-NB15 (`Normal` + 9 lớp tấn công; loại bỏ cột nhị phân `label`).
- **2 câu hỏi cốt lõi của nhóm:**
    1. *Pha Huấn luyện:* Chia việc bằng PyTorch DDP sang 2 máy EC2 CPU có thực sự nhanh hơn 1 máy và giữ nguyên chất lượng?
    2. *Pha Phục vụ (Cloud-Native):* Khi tách trạng thái sang Redis và mở rộng ngang qua Nginx LB + MQTT trên cùng 2 máy đó, hiệu năng chịu tải thay đổi ra sao ở 100–500 người dùng?

### Slide 3: Dữ liệu UNSW-NB15 & Mô hình MLP 10 lớp
- **Dữ liệu chính thức:** `175.341` dòng train (tách `140.273` fit / `35.068` val bằng `StratifiedGroupKFold`) và `82.332` dòng test độc lập; `194` đặc trưng sau tiền xử lý (`log1p` + z-score + one-hot fit-only trên train).
- **Mất cân bằng nghiêm trọng:** `Normal` (`44.800` mẫu) gấp `430×` lớp hiếm `Worms` (`104` mẫu) → dùng trọng số lớp toàn cục $w_c = (N / (K \cdot n_c))^\alpha$.
- **Mô hình PyTorch MLP:** `194 → 512 → 256 → 128 → 64 → 10`, tổng **272.970 tham số** ($\approx 1{,}09\text{ MB}$ float32).

### Slide 4: Hạ tầng AWS EC2 & An toàn mạng VPC
- **Tài nguyên (AWS Free plan, Region `ap-southeast-2` Sydney, AZ `ap-southeast-2c`):**
    - 2 máy ảo `m7i-flex.large` (2 vCPU, 8 GiB RAM, Ubuntu 24.04 LTS, không GPU).
    - `ddp-node-0` (`172.31.31.153`) và `ddp-node-1` (`172.31.27.44`) cùng VPC `172.31.0.0/16` và cùng subnet.
- **Bảo mật:** Security Group `ddp-workers` chỉ mở SSH theo IP từng thành viên, mở nội bộ giữa hai máy (DDP Gloo, Redis `6379`, MQTT `1883`, API `8101–8202`); không công khai cổng Ingest/Redis/MQTT ra Internet; Dashboard truy cập qua SSH tunnel (`-L`).
- **Kiểm soát chi phí:** `0,1247 USD/giờ/máy` (~6 USD/ngày nếu bật liên tục) → Stop máy sau mỗi phiên làm việc.

### Slide 5: Thiết kế Huấn luyện phân tán PyTorch DDP
- **Backend:** PyTorch Distributed (`Gloo` trên CPU), launcher tự chọn rank theo hostname (`run_two_nodes.sh`).
- **Kỹ thuật đảm bảo công bằng toán học:**
    - Chia batch toàn cục rời nhau (`batch[rank::world_size]`), không trùng mẫu, không bỏ sót.
    - Chuẩn hóa weighted cross-entropy theo tổng trọng số toàn batch toàn cục.
    - Đánh giá phân tán không padding (`all_reduce(SUM)` ma trận nhầm lẫn).
- **10 cấu hình đối chiếu (`suite01`):** thay đổi từng biến một — số máy, trọng số $\alpha \in \{0{,}25; 0{,}50; 0{,}75\}$, batch $256 \to 512$, batch phân tầng (`stratified`), seed 43, và `Local SGD` (đồng bộ sau 4 / 8 bước).

### Slide 6: Kết quả Huấn luyện DDP (`suite01`) & Kiểm định 3-Seed (1–4 vCPU)
- **Hình chèn:** `archive/distributed_training_starter/figures/ddp_multiseed_scaling.png` (và tùy chọn `ddp_suite01_overview.png`).
- **Bảng tóm tắt 3-seed (`42, 43, 44`, $\alpha = 0{,}25$, 8 epoch):**
    - `r1_t1` (1 vCPU): `28,36 ± 0,26 s` | Speedup `1,00×` | Val Macro-F1 `0,5720 ± 0,0083`
    - `r1_t2` (2 vCPU): `28,73 ± 1,17 s` | Speedup `0,99×` | Val Macro-F1 `0,5720 ± 0,0083`
    - `r2_t1` (2 vCPU): `28,61 ± 0,62 s` | Speedup `0,99×` | Val Macro-F1 `0,5702 ± 0,0039`
    - `r2_t2` (4 vCPU): `28,51 ± 0,56 s` | Speedup `1,00×` | Val Macro-F1 `0,5702 ± 0,0039`
- **Giải thích định lượng (Định luật Amdahl):** ~70% thời gian mỗi epoch là chi phí cố định mỗi bước (~4 ms/bước, trong đó All-Reduce `1,09 MB` mất `1,1–1,2 ms` × 548 bước/epoch). Tăng batch lên `512` (`16,55 s`, -33,5%) hoặc Local SGD 8 bước (`12,77 s`) giảm thời gian hiệu quả hơn thêm máy.

### Slide 7: Chất lượng Phân loại & Đánh giá Test Chính thức (82.332 mẫu)
- **Hình chèn:** `archive/distributed_training_starter/figures/ddp_suite01_per_class.png` hoặc `ddp_suite01_confusion.png`.
- **Kết quả Test checkpoint Web Demo (`cmp_suite01_r2_stratified`, epoch 8, `0,42 s` trên CPU):**
    - **Accuracy:** `71,42%` | **Macro-F1:** `0,4576` | **Rare Macro-F1:** `0,1412` (cao hơn cả `r1_a025` `0,4517` và `r2_a025` `0,4462`).
    - Lớp mạnh: `Generic` (`0,981`), `Reconnaissance` (`0,822`), `Normal` (`0,782`), `Exploits` (`0,662`), `Shellcode` recall `84,7%`.
    - Lớp khó: `Analysis` (recall `0%`, nhầm sang `DoS`/`Exploits`), `Normal` bị nhầm `Fuzzers` do lệch phân phối giữa tệp train và test gốc UNSW-NB15.

### Slide 8: Chuyển đổi sang Kiến trúc Cloud-Native (Docker + Nginx + Redis + MQTT)
- **Sơ đồ kiến trúc (vẽ gọn trên slide):**
    - `Cảm biến (node_monitor.py --transport mqtt)` → **Mosquitto (`:1883`, `ids/flows`)** → **`mqtt-bridge`** → **Nginx LB (`:8002`, `least_conn`)** → 4 container API stateless (**`node0-a`, `node0-b`, `node1-a`, `node1-b`**).
    - Cả 4 container dùng chung **Redis 7 (`:6379`)**: `ids:detections`, `ids:counts`, `ids:sensors`, `ids:dedup` và phát **Pub/Sub `ids:events`** để đẩy **SSE realtime (`GET /api/stream`)** qua **Nginx (`:8001`)** tới trình duyệt.
- **Điểm mạnh kỹ thuật:**
    - Chuyển chế độ tức thì `single` ↔ `cluster` qua `deploy/switch_nginx.sh`.
    - Header `X-Served-By` + nhãn `Replica` trên UI minh bạch hóa phân tải.
    - Bảo toàn 100% tương thích ngược (không đặt `REDIS_URL` vẫn chạy RAM và pass 42/42 unit tests + JS smoke test).

### Slide 9: Tính năng Import New Dataset & Bảo mật API
- **Luồng `POST /api/dataset/import`:**
    - Hỗ trợ upload CSV từ Dashboard (`web_dashboard.html`) hoặc gọi trực tiếp qua Ingest API (`:8002` kèm Bearer token).
    - **Batch inference:** tiền xử lý + suy luận hàng loạt bằng `preprocess.joblib` + MLP; lưu bản sao kiểm toán kèm timestamp vào `imported_datasets/`.
- **Hàng rào bảo vệ:**
    - Giới hạn cứng `5 MB` và `5.000 dòng` (`413` nếu vượt ngưỡng, `422` nếu thiếu cột/giá trị âm/NaN).
    - Cổng Web (`:8001`) mặc định chặn `POST` (`405`); chỉ bật tuyến import trong Docker bằng `ALLOW_WEB_IMPORT=1` → **không lộ Bearer token** trong Nginx hay JS trình duyệt.
    - Chống trùng lặp retry `(sensor_id, flow_id)` và chống CSV formula injection khi xuất file.

### Slide 10: Kết quả Kiểm thử Tải lớn Locust (`SINGLE` vs `CLUSTER`)
- **Hình chèn:** `deploy/loadtest_results/loadtest_single_vs_cluster.png`.
- **Thiết lập:** Locust chạy từ `ddp-node-1` sang Nginx `ddp-node-0`; hỗn hợp **70% `POST /api/predict` (unique `flow_id`) / 20% `GET /api/detections` / 10% `GET /api/schema`**; 60 giây/bậc; tổng **82.772 yêu cầu**.
- **Bảng số liệu nổi bật:**
    - **100 users:** `146,4 → 276,7 RPS` (**1,89×**) | p95 `860 → 410 ms` (**-52,3%**) | Lỗi `0%`
    - **300 users:** `141,7 → 274,7 RPS` (**1,94×**) | p95 `2.900 → 1.800 ms` (**-37,9%**) | Lỗi `0%`
    - **500 users:** `139,4 → 271,2 RPS` (**1,95×**) | p95 `5.100 → 3.100 ms` (**-39,2%**) | Lỗi `0%`
- **Điểm sáng:** Hiệu suất mở rộng **97,5%** theo số nút vật lý (2 EC2); `GET /api/detections` giữ p95 chỉ `62 ms` ngay cả khi 500 users đang tải tối đa!

### Slide 11: Tổng hợp Đối chiếu — DDP (1,00×) vs Stateless Serving (1,95×)
- **Thông điệp cốt lõi (Takeaway đắt giá nhất của bài thuyết trình):**
    - *Cùng 2 máy EC2 `m7i-flex.large`, cùng VPC, cùng mô hình MLP 273K tham số:*
    - **Huấn luyện DDP:** Đồng bộ chặt (`548` All-Reduce/epoch) → **Communication-bound → Speedup 1,00×** (chỉ nên phân tán khi mô hình/dữ liệu lớn hoặc có GPU/NCCL).
    - **Phục vụ suy luận Stateless:** Tách trạng thái sang Redis → **Embarrassingly parallel → Speedup 1,95×**, giảm p95 tới **52%**, lỗi **0%**.
- **Bài học kiến trúc đám mây:** Chọn đúng kỹ thuật phân tán theo bản chất tải (Amdahl's Law), không áp dụng phân tán mù quáng.

### Slide 12: Kịch bản Live Demo trực tiếp (3 phút)
*(Slide trình chiếu gọn 4 bước trong lúc thực hiện demo thực tế trên cụm EC2)*
1. **Kiểm chứng cân bằng tải 4 replica:** gọi `curl -sI http://127.0.0.1:8001/api/schema` nhiều lần → thấy `X-Served-By` luân phiên `node0-a`, `node0-b`, `node1-a`, `node1-b`.
2. **Mở Web Dashboard qua SSH tunnel:** chỉ ra nhãn `Replica: node...` và kết nối SSE `Live`.
3. **Bắn luồng cảm biến qua MQTT:** chạy `node_monitor.py --transport mqtt --mqtt-host 172.31.31.153 --interval 1` → luồng đi qua Mosquitto → `mqtt-bridge` → Nginx → 4 API → Redis Pub/Sub → cảnh báo nhảy realtime trên Dashboard.
4. **Demo Import New Dataset (.csv):** chọn tệp `monitor_demo.csv` (50 dòng) trên thẻ Import của Dashboard → bấm **Upload & Phân tích** → hiển thị tức thì số dòng phân loại, phân bố lớp, thời gian xử lý (ms) và tên container `served_by` vừa xử lý.

### Slide 13: Thiết kế Mở rộng 1.000–5.000 Users trên AWS (Capacity Planning)
- **Kiến trúc đích AWS Multi-AZ:** `ALB + WAF` → `ECS / Auto Scaling Group` (Private Subnets) ↔ `ElastiCache for Redis (Multi-AZ)` + `AWS IoT Core / MSK` + `S3` + `CloudWatch`.
- **Công thức định cỡ từ số đo thực tế:**
    - Bão hòa đo được: `271,2 RPS / 2 nút ≈ 135,6 RPS/nút` → ở **biên sử dụng an toàn 70%**: **`~95 RPS/nút`** (nếu áp biên 70% kép cho burst/AZ failover: `66,5 RPS/nút`).
- **Bảng quy hoạch nhanh (`m7i-flex.large`, hồ sơ `0,5 RPS/user` khớp `--interval 2`):**
    - `1.000 users` (`500 RPS`) → **6–8 nút** (`~0,72–0,96 USD/giờ`, hoặc **2** nút `c7i.2xlarge`).
    - `2.500 users` (`1.250 RPS`) → **14–19 nút** (`~1,68–2,27 USD/giờ`, hoặc **4–5** nút `c7i.2xlarge`).
    - `5.000 users` (`2.500 RPS`) → **27–38 nút** (`~3,23–4,55 USD/giờ`, hoặc **7–10** nút `c7i.2xlarge`).
- **Đòn bẩy tối ưu:** ONNX Runtime + micro-batching (tăng 3–5× RPS/vCPU) + Spot Instance & Target Tracking Auto Scaling (giảm 60–70% chi phí).

### Slide 14: Kết luận, Quản trị Chất lượng & Minh bạch AI
- **4 thành tựu chính:** (1) Cụm AWS EC2 an toàn trong Free plan; (2) Thực nghiệm DDP 10 cấu hình + 3-seed (1–4 vCPU) phân tích sâu điểm nghẽn Amdahl; (3) Hệ thống Cloud-Native 8 container + MQTT + Import CSV đạt **1,95× RPS / 0% lỗi** ở 500 users; (4) Bộ kiểm thử tự động 100% PASS (`42 passed` pytest + JS smoke test).
- **Minh bạch sử dụng AI:** Khai báo đầy đủ công cụ (OpenAI Codex, Claude Code, Antigravity); áp dụng kỷ luật **mọi số liệu đều truy xuất trực tiếp từ log/CSV/JSON chạy thật trên EC2**, không dùng số liệu ước đoán.
- **Lời cảm ơn & Q&A.**

---

## Phần 2 — Bộ Câu hỏi Phản biện Thường gặp & Cách Trả lời Dựa trên Số liệu Thật

### Câu 1: "Tại sao nhóm chạy DDP trên 2 máy EC2 mà speedup chỉ quanh 1,00× (thậm chí không nhanh hơn 1 máy 1 luồng)? Vậy làm DDP có vô ích không?"
- **Trả lời:** Không vô ích — đây chính là **phát hiện thực nghiệm quan trọng nhất** chứng minh Định luật Amdahl trong hệ thống phân tán.
- **Số liệu chứng minh:** Mô hình MLP của bài toán chỉ có `272.970` tham số (`1,09 MB` float32), dữ liệu fit `140.273` dòng, batch 256 (548 bước/epoch). Qua phép đo đối chiếu batch 256 vs 512 và SGD đồng bộ 1/4/8 bước, nhóm tách được: **~70% thời gian mỗi epoch (~4,0 ms/bước)** là chi phí cố định mỗi bước (All-Reduce `1,09 MB` qua Gloo mất `1,1–1,2 ms`, bước Adam và overhead Python), chỉ **~30%** là tính toán forward/backward chia được. Ngay cả khi mở rộng lên 4 vCPU (`r2_t2`, 3 seed), thời gian vẫn là `28,51 ± 0,56 s` so với `28,36 ± 0,26 s` ở 1 vCPU (`r1_t1`).
- **Kết luận kỹ thuật:** Để DDP có speedup cao, cần tăng tỷ lệ tính toán/truyền thông — tăng batch lên 512 đã giảm thời gian **33,5%** (`24,88 → 16,55 s`), Local SGD 8 bước giảm thêm **27%**, hoặc áp dụng cho mô hình lớn / tập raw đầy đủ 2,54 triệu dòng / GPU với NCCL.

### Câu 2: "Tại sao trên cùng 2 máy EC2 đó, huấn luyện DDP chỉ đạt 1,00× còn phục vụ suy luận Cluster lại đạt tới 1,95×?"
- **Trả lời:** Do sự khác biệt căn bản về **mức độ ghép nối (coupling)** giữa hai loại workload:
    - Huấn luyện DDP là **tightly coupled**: mọi bước phải chờ điểm hẹn đồng bộ gradient toàn cục giữa hai máy.
    - Suy luận Stateless là **embarrassingly parallel**: mỗi request `POST /api/predict` độc lập hoàn toàn. Khi nhóm đưa trạng thái (lịch sử, bộ đếm, dedup) ra Redis và đặt 4 container sau Nginx `least_conn`, cả 4 vCPU của 2 máy chạy song song gần như toàn thời gian.
- **Số liệu:** Từ `139,38 RPS` (1 replica) lên `271,21 RPS` (4 replicas, 2 máy) ở 500 users — đạt **1,95×** tức **97,5% hiệu suất mở rộng tuyến tính** theo số máy vật lý, đồng thời giảm p95 từ `5.100 ms` xuống `3.100 ms` (-39,2%) và p95 ở 100 users giảm **52,3%** (`860 → 410 ms`).

### Câu 3: "Khi chạy 4 replica sau Nginx, tại sao không dùng Sticky Session (ip_hash) cho Dashboard SSE mà lại phải thêm Redis và Pub/Sub?"
- **Trả lời:** Sticky Session chỉ ghim **người xem Dashboard** vào 1 container cố định, nhưng **luồng dữ liệu cảm biến** (`POST /api/predict` qua Nginx `least_conn` hoặc `mqtt-bridge`) lại được rải đều sang cả 4 container ở cả 2 máy!
- Nếu không có Redis chia sẻ trạng thái và Redis Pub/Sub (`ids:events`), một trình duyệt bám vào `node0-a` sẽ **bỏ lỡ 75% cảnh báo tấn công** vừa được xử lý ở `node0-b`, `node1-a` và `node1-b`, đồng thời bộ đếm tổng và chống trùng lặp retry `(sensor_id, flow_id)` sẽ sai lệch giữa các nút.
- Redis giải quyết triệt để cả hai bài toán: (1) lưu trữ nhất quán (`ids:detections`, `ids:counts`, `ids:sensors`, `ids:dedup`) và (2) fan-out sự kiện realtime tới mọi kết nối SSE ở bất kỳ replica nào.

### Câu 4: "Trong bài đo Load Test, làm sao đảm bảo Locust thực sự chạy suy luận AI chứ không bị cache hoặc dedup trả kết quả cũ?"
- **Trả lời:** Nhóm kiểm soát chặt điều này ngay trong `deploy/locustfile.py`:
    - Mỗi request `POST /api/predict` sinh một `flow_id` duy nhất bằng `f"locust-{uuid4().hex}"`, nên bảng `ids:dedup` không bao giờ trúng cache và **100% yêu cầu POST đều phải đi qua đầy đủ chuỗi**: parse JSON → validate 42 trường → `preprocess.joblib` (log1p + z-score + one-hot 194 chiều) → forward PyTorch MLP → ghi Redis + publish Pub/Sub.
    - Ngoài ra, nhóm chạy `FLUSHDB` trên Redis trước mỗi chế độ và theo dõi header `X-Served-By` để xác nhận ở chế độ `SINGLE` 100% traffic vào `node0-a`, còn ở chế độ `CLUSTER` traffic phân bổ đều sang cả 4 replica.

### Câu 5: "Tại sao nhóm chọn tỉ lệ 0% lỗi ở 500 users? Có phải 500 users vẫn còn nhẹ hoặc Locust không tạo đủ tải?"
- **Trả lời:** Thực tế ở 500 users hệ thống **đã đi vào vùng bão hòa CPU**, thể hiện rõ ở việc thông lượng giữ phẳng (`276,7 → 274,7 → 271,2 RPS`) trong khi độ trễ xếp hàng tăng tuyến tính theo Định luật Little (`avg 231 → 908 → 1.539 ms`; `p95 410 → 1.800 → 3.100 ms`).
- Tỷ lệ lỗi bằng **0,00%** (trên 82.772 yêu cầu) chứng minh cấu hình timeout (`proxy_read_timeout 120s`), hàng đợi kết nối (`worker_connections 2048`), đa luồng `ThreadingHTTPServer` và Redis pool đủ ổn định để hệ thống **bão hòa êm (graceful degradation)** không sập kết nối hay văng lỗi 502/504. Đây cũng là cơ sở để nhóm chọn ngưỡng thiết kế an toàn 70% (`95 RPS/node`, ứng với vùng p95 thấp quanh 300–400 ms) thay vì chạy sát ngưỡng bão hòa.

### Câu 6: "Tại sao lớp `Analysis` có Recall = 0% và `Normal` bị nhầm nhiều sang `Fuzzers` trên tập test chính thức (82.332 mẫu)?"
- **Trả lời:** Có hai nguyên nhân đã được kiểm chứng từ ma trận nhầm lẫn (`test_confusion.csv`) và phân tích dữ liệu gốc (`unsw/raw.py`):
    1. **Độ lệch phân phối của bộ CSV chia sẵn UNSW-NB15:** tỷ lệ và đặc trưng của `Normal` và `Fuzzers` trong `UNSW_NB15_testing-set.csv` khác đáng kể so với `training-set.csv`, khiến `9.967/37.000` mẫu `Normal` bị nhầm sang `Fuzzers` (hiện tượng lặp lại ở mọi cấu hình trong Bảng 6.6.1).
    2. **Chồng lấn đặc trưng vật lý ở mức flow:** trong `UNSW-NB15`, các lớp `Analysis`, `Backdoor`, `DoS` và `Exploits` chia sẻ nhiều vector đặc trưng trùng nhau ở mức luồng mạng (ngay cả oracle lý tưởng ở mức vector cũng chỉ có trần recall `Analysis ≈ 0,23`, `Backdoor ≈ 0,16` trên dữ liệu raw). Trên tập test, `539/677` mẫu `Analysis` bị dự đoán là `DoS` và `138/677` là `Exploits` — tức vẫn bị phát hiện là **tấn công** chứ không bỏ lọt sang `Normal` (`0` mẫu `Analysis` bị đoán nhầm thành `Normal`!).

### Câu 7: "Tại sao trong Docker Compose, nhóm mở `ALLOW_WEB_IMPORT=1` trên cổng `:8001`? Làm vậy có phá vỡ kiến trúc bảo mật cũ không?"
- **Trả lời:** Không — đây là lựa chọn có chủ đích để **tránh lỗ hổng bảo mật lớn hơn**:
    - Nếu để Nginx proxy `/api/dataset/import` sang cổng Ingest `:8002`, ta buộc phải nhúng chuỗi `Bearer <token>` dưới dạng plain-text ngay trong file cấu hình Nginx (dễ bị rò rỉ vào Git hoặc log).
    - Thay vào đó, nhóm giữ mặc định `ALLOW_WEB_IMPORT=0` (khi chạy chuẩn, cổng `:8001` vẫn trả `405` cho mọi `POST` và pass 100% `tests/test_web_demo.py`). Trong cụm Docker triển khai sau SSH tunnel/ALB, `ALLOW_WEB_IMPORT=1` chỉ mở đúng một tuyến `POST /api/dataset/import` với giới hạn cứng `5 MB / 5.000 dòng`, còn toàn bộ tuyến nhạy cảm (`/api/predict`, `/api/heartbeat`) vẫn khóa chặt trên cổng `:8002` với Bearer token. Khi lên AWS thực tế, tuyến Web `:8001` sẽ đặt sau xác thực người dùng (AWS Cognito / OIDC ở ALB).

### Câu 8: "Trong cụm hiện tại, Nginx, Redis và Mosquitto đều chạy trên `ddp-node-0`. Nếu `ddp-node-0` chết thì hệ thống có sập không?"
- **Trả lời:** **Có** — nhóm thừa nhận thẳng đây là **Single Point of Failure (SPOF)** trong giới hạn 2 máy ảo của gói AWS Free plan (nhóm đã nêu rõ trong phần Hạn chế và Kiến trúc AWS ở Chương 7).
- Vì chỉ có 2 máy EC2, nhóm ưu tiên đặt tầng điều phối tập trung trên Node 0 để chứng minh khả năng nhân bản ngang stateless của tầng ứng dụng suy luận sang Node 1. Trong kiến trúc sản phẩm 1.000–5.000 users (Slide 13), ba thành phần này được thay bằng dịch vụ quản lý **Multi-AZ** không SPOF: **ALB**, **Amazon ElastiCache Replication Group (Multi-AZ)** và **AWS IoT Core / Amazon MSK**.

### Câu 9: "Với 5.000 người dùng đồng thời cần 27–38 máy `m7i-flex.large` thì có quá đắt không? Nhóm tối ưu bằng cách nào?"
- **Trả lời:** Số 27–38 nút là phép ngoại suy tuyến tính trực tiếp từ cấu hình benchmark hiện tại (`m7i-flex.large` 2 vCPU, Python `http.server` suy luận từng mẫu đơn lẻ) để làm mốc định cỡ cơ sở. Trên thực tế triển khai AWS, nhóm kết hợp **3 đòn bẩy giảm chi phí mạnh**:
    1. Chuyển sang dòng tối ưu CPU **`c7i.2xlarge` (8 vCPU)** → giảm 4× số máy (còn 7–10 máy).
    2. Chuyển runtime sang **FastAPI/Uvicorn + ONNX Runtime + dynamic micro-batching** (gom 8–32 flow trong 5 ms — nhớ rằng MLP chỉ mất `0,42 s` cho `82.332` mẫu khi chạy theo lô, tức ~195.000 mẫu/giây ở dạng batch!) → tăng 3–5× năng lực mỗi vCPU.
    3. Dùng **ECS Auto Scaling (Target Tracking 65–70% CPU)** kết hợp **EC2 Spot Instance** (giảm 60–70% giá giờ) để chỉ trả tiền đúng theo đường cong lưu lượng thực tế.

### Câu 10: "Nhóm dùng công cụ AI hỗ trợ viết code và báo cáo, làm sao đảm bảo các con số không bị AI bịa ra?"
- **Trả lời:** Nhóm áp dụng nguyên tắc kiểm chứng hai lớp và đã ghi rõ trong Chương AI Usage Declaration:
    1. **Mọi số liệu trong báo cáo đều truy xuất trực tiếp từ file artifact thật sinh ra trên EC2** (`comparison_suite01.csv`, `multiseed_scaling_summary.csv`, `cmp_suite01_r2_stratified/heldout_test.json`, `deploy/loadtest_results/*/stats_stats.csv`).
    2. **Mọi thay đổi mã nguồn đều được khóa bằng bộ kiểm thử tự động** (`42 passed` trên `pytest tests -v` và `node tests/web_dashboard_smoke.js`), cùng quy trình review trực tiếp từng trang báo cáo và đối chiếu lại với log thật trên `ddp-node-0`.
