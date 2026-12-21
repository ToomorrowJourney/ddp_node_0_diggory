# Kịch bản Lời thoại Thuyết trình (Speaker Notes) — CO3141 Điện toán Đám mây

**Tệp slide tương ứng:** `docs/slides/slides_final_cloud_native.pdf` (18 slide chính + 6 phụ lục `B1–B6`)  
**Nhóm thực hiện:** Lớp L01 — Nhóm 15 (HCMUT) | **GVHD:** TS. Nguyễn Quang Hùng  
**Tổng thời lượng trình bày:** **13–14 phút** (kèm **3 phút Live Demo trực tiếp** ở cuối)

---

## Phân bổ thời lượng tổng thể

| Phần | Slide | Thời lượng | Người nói gợi ý |
|---|---|---:|---|
| Phần 1 — Mở đầu & Bài toán | `01–03` | 2,0 phút | Thành viên 1 |
| Phần 2 — Hạ tầng AWS & Huấn luyện phân tán DDP | `04–08` | 4,0 phút | Thành viên 2 & 3 |
| Phần 3 — Cloud-Native, MQTT & Load Test 500 users | `09–15` | 6,0 phút | Thành viên 4 & 5 |
| Phần 4 — Tổng kết & Live Demo 3 bước | `16–18` | 2,0 phút (+3 phút Demo) | Cả nhóm / Đại diện |

---

## Phần 1 — Mở đầu & Bài toán (Slide 01–03 · 2,0 phút)

### Slide 01 — Trang bìa (0:20)
> Kính chào Thầy và các bạn. Hôm nay Nhóm 15 xin trình bày đồ án môn Điện toán Đám mây với đề tài: **"Huấn luyện phân tán PyTorch DDP và Hệ thống Phát hiện Tấn công Mạng Cloud-Native trên AWS EC2"**. Nhóm chúng em gồm 5 thành viên dưới sự hướng dẫn của Thầy TS. Nguyễn Quang Hùng.

### Slide 02 — Bối cảnh, Mục tiêu & Toàn cảnh 2 giai đoạn (0:50)
> Trong thực tế, một hệ thống phát hiện xâm nhập mạng (IDS) trên đám mây phải giải quyết hai bài toán hoàn toàn khác nhau: đầu tiên là **huấn luyện mô hình** trên dữ liệu lưu lượng mạng lớn, và thứ hai là **đưa mô hình đó ra phục vụ suy luận thời gian thực** khi hàng trăm cảm biến và người vận hành truy cập cùng lúc.
>
> Vì vậy nhóm xây dựng một quy trình khép kín gồm **hai giai đoạn chạy thật trên cặp máy ảo AWS EC2**:
> - **Giai đoạn 1:** Huấn luyện phân tán PyTorch DDP để trả lời câu hỏi: *thêm máy EC2 CPU có thực sự rút ngắn thời gian huấn luyện và giữ nguyên chất lượng không?*
> - **Giai đoạn 2:** Lấy chính checkpoint tốt nhất từ Giai đoạn 1 đóng gói thành cụm **Cloud-Native 8 container** với Docker, Nginx Load Balancer, Redis Pub/Sub và MQTT, rồi kiểm thử tải lên tới 500 người dùng đồng thời để đo khả năng mở rộng ngang.

### Slide 03 — Dữ liệu UNSW-NB15, Kiến trúc MLP & Trực giác mất cân bằng lớp (0:50)
> Nhóm sử dụng bộ dữ liệu UNSW-NB15 với bài toán phân loại đa lớp **10 nhóm lưu lượng** (`Normal` và 9 loại tấn công), bỏ hoàn toàn cột nhị phân `label`. Từ 42 đặc trưng thô ban đầu, bộ tiền xử lý chỉ học thống kê trên tập train chuyển đổi thành **194 đặc trưng đầu vào** cho mạng MLP 4 tầng ẩn gồm khoảng **273 nghìn tham số** (~1,09 MB).
>
> Điểm khó lớn nhất của dữ liệu là **mất cân bằng cực mạnh**: lớp `Normal` có 44.800 mẫu nhưng lớp `Worms` chỉ có 104 mẫu, chênh nhau tới 430 lần. Thay vì đánh giá bằng Accuracy dễ gây ảo giác, nhóm phạt nặng hơn khi mô hình bỏ sót lớp hiếm, kết hợp rải đều lớp hiếm qua **batch phân tầng**, và chấm điểm chính bằng **Macro-F1** cùng **Rare Macro-F1**. *(Nếu Thầy cần xem chi tiết công thức chuẩn hóa, nhóm đã chuẩn bị sẵn ở Phụ lục B1).*

---

## Phần 2 — Hạ tầng AWS & Huấn luyện phân tán DDP (Slide 04–08 · 4,0 phút)

### Slide 04 — Hạ tầng AWS EC2, Mạng nội bộ VPC & Bảo mật (0:50)
> Toàn bộ thí nghiệm chạy trên **2 máy ảo EC2 `m7i-flex.large`** tại Region Sydney (`ap-southeast-2c`) nằm trong gói AWS Free plan: mỗi máy 2 vCPU, 8 GiB RAM. Ổ đĩa EBS của `ddp-node-0` được mở rộng lên **30 GiB** để chứa cụm Docker, còn `ddp-node-1` là **20 GiB**.
>
> Về bảo mật mạng, nhóm thiết lập Security Group `ddp-workers` rất chặt: **tuyệt đối không mở SSH ra `0.0.0.0/0`**, chỉ cho phép đúng IP `/32` của từng thành viên kèm khóa ED25519 riêng; toàn bộ lưu lượng nhạy cảm như đồng bộ DDP Gloo, Redis, MQTT và API nội bộ chỉ đi qua IP riêng trong VPC, còn Dashboard được mở qua SSH tunnel.

### Slide 05 — Cơ chế PyTorch DDP & Ring All-Reduce trực quan (0:45)
> Ở mỗi bước huấn luyện, một batch toàn cục 256 mẫu được chia đều không trùng lặp: `ddp-node-0` xử lý 128 mẫu chẵn, `ddp-node-1` xử lý 128 mẫu lẻ. Hai máy tính toán song song rồi trao đổi vector gradient 1,09 MB qua cơ chế **Ring All-Reduce** của backend Gloo để cập nhật trọng số giống hệt nhau.
>
> Nhờ một script duy nhất tự nhận diện rank theo hostname, và bước đánh giá validation được chia đôi không padding rồi cộng ma trận nhầm lẫn, quá trình kiểm định đạt tăng tốc **1,87 lần** và hoàn toàn nhất quán giữa các máy.

### Slide 06 — Thực nghiệm DDP 1–4 vCPU: Kiểm định 3 Seed (0:50)
> Để kết luận khách quan và khắc phục hạn chế của phép đo 1 lần trước đây, nhóm chạy lặp **3 seed độc lập (42, 43, 44)** trên 4 cấu hình từ **1 vCPU đến 4 vCPU** trong điều kiện CPU sạch 100%.
>
> Kết quả trên biểu đồ cho thấy một phát hiện rất thú vị: khi tăng gấp bốn lần số vCPU từ `r1_t1` lên `r2_t2`, thời gian huấn luyện 8 epoch gần như **đi ngang quanh 28,4 đến 28,5 giây** — tương ứng speedup chỉ đạt **1,00 ± 0,01 lần**. Bù lại, chất lượng phân loại giữa 1 máy và 2 máy gần như tương đương hoàn toàn (`Val Macro-F1` 0,572 so với 0,570, chênh lệch nhỏ hơn cả dao động giữa các seed).

### Slide 07 — Giải mã điểm nghẽn DDP & Chiến lược tăng tốc thực tế (0:50)
> Tại sao tăng lên 4 vCPU mà tốc độ vẫn không cải thiện? Khi bóc tách thời gian mỗi epoch theo **Định luật Amdahl**, chúng em phát hiện khoảng **70% thời gian là chi phí cố định mỗi bước** (khoảng 4 ms/bước cho bước cập nhật Adam, Python và 548 lần đồng bộ All-Reduce 1,09 MB qua Gloo tốn 1,1–1,2 ms/lần), trong khi phần tính toán chia được chỉ chiếm **30%**.
>
> Từ chẩn đoán đó, nhóm thử hai giải pháp giảm số lần đồng bộ:
> - **Tăng batch từ 256 lên 512** cắt một nửa số lần đồng bộ và **giảm ngay 33,5% thời gian** (từ 24,9 s xuống 16,5 s) mà Macro-F1 vẫn giữ vững.
> - **Local SGD đồng bộ sau 8 bước** giảm thêm 26,7% thời gian, nhưng do SGD thiếu momentum chưa học được lớp hiếm sau 8 epoch (`Rare F1 = 0`) nên chưa thể thay thế Adam.

### Slide 08 — Chất lượng Validation vs Test chính thức & Chọn Checkpoint (0:45)
> Trước khi đưa vào hệ thống phục vụ, nhóm chấm chính thức **đúng một lần** checkpoint `r2_stratified` trên toàn bộ **82.332 mẫu tập test**. Kết quả đạt **Accuracy 71,42%**, **Macro-F1 0,4576** — vượt cả hai mốc cùng trọng số trước đó — và đặc biệt thời gian suy luận toàn bộ 82 nghìn mẫu trên CPU chỉ mất **0,42 giây**.
>
> Khoảng cách giữa Validation và Test xuất phát từ độ lệch phân phối vốn có của hai file CSV gốc UNSW-NB15 khiến nhiều mẫu `Normal` bị nhầm sang `Fuzzers`, nhưng mô hình vẫn nhận diện rất tốt `Generic`, `Reconnaissance`, `Exploits` và bắt được tới 85% `Shellcode`.

---

## Phần 3 — Mở rộng Cloud-Native, MQTT & Kiểm thử tải lớn (Slide 09–15 · 6,0 phút)

### Slide 09 — Kiến trúc cụm Cloud-Native 8 Container trên 2 EC2 (1:00)
> Chuyển sang Giai đoạn 2: ở bản demo cũ, lịch sử dự đoán lưu trong RAM của một tiến trình duy nhất nên không thể nhân bản sang nhiều máy. Nhóm đã tái kiến trúc hoàn toàn thành cụm **Cloud-Native 8 container Docker** chạy trên cả hai EC2:
> - **Trên Node 0 (6 container):** Redis 7 giữ toàn bộ trạng thái dùng chung và kênh Pub/Sub; Mosquitto nhận luồng cảm biến MQTT; `mqtt-bridge` chuyển tiếp luồng vào **Nginx Load Balancer (`least_conn`)**; và 2 container API stateless `node0-a`, `node0-b`.
> - **Trên Node 1 (2 container):** 2 container API stateless `node1-a`, `node1-b` cùng đọc/ghi về Redis trên Node 0.
>
> Mỗi container đều ghim `OMP_NUM_THREADS=1` để không tranh chấp CPU, gắn tiêu đề `X-Served-By` để quan sát phân tải, và có script `switch_nginx.sh` chuyển nóng giữa chế độ 1 replica và 4 replica mà không cần build lại.

### Slide 10 — Luồng Realtime MQTT → SSE, Import CSV & Bảo mật (0:55)
> Hệ thống mở rộng nổi bật ở ba điểm kỹ thuật:
> 1. **Tách ghép cảm biến bằng MQTT và đẩy realtime qua Redis Pub/Sub:** cảm biến trên Node 1 phát JSON qua Mosquitto, bất kỳ replica nào xử lý xong đều phát sự kiện lên kênh `ids:events` để mọi trình duyệt kết nối SSE cập nhật ngay tức thì mà **không cần Sticky Session**.
> 2. **Tính năng Import New Dataset (.csv):** cho phép người vận hành tải lên file CSV mới tới 5.000 dòng / 5 MB để suy luận ma trận theo lô một lần — xử lý 50 dòng chỉ mất chưa tới **15 mili-giây**.
> 3. **Bảo mật nhiều lớp:** tách riêng cổng Web `:8001` và cổng Ingest `:8002` bắt buộc Bearer token 48 ký tự; tuyến Import trên Dashboard được bật an toàn qua cờ môi trường `ALLOW_WEB_IMPORT=1` nên tuyệt đối không lộ token trong file Nginx hay JavaScript trình duyệt.

### Slide 11 — Bằng chứng triển khai thực tế (Live Screenshots) (0:50)
> Đây là 3 ảnh chụp thật từ cụm 2 EC2 đang chạy:
> - **Ảnh (a) bên trái:** Web Dashboard hiển thị 30 flow live từ luồng MQTT của `ddp-node-1`. Thầy có thể thấy một chi tiết rất đắt giá: thanh trạng thái phía trên báo giao diện đang được phục vụ bởi **`Replica: node1-a`**, trong khi cảnh báo `Fuzzers 84%` mới nhất lại vừa được tính toán trên **`Replica: node0-a`** — chứng minh Redis Pub/Sub đồng bộ xuyên hai máy theo thời gian thực!
> - **Ảnh (b):** Kết quả tính năng Import CSV chạy 50 dòng trong **14,59 ms** trên `node0-a`.
> - **Ảnh (c):** Terminal kiểm chứng 8/8 container đang `Up` trên cả hai máy và 8 request liên tiếp qua Nginx trả về đủ 4 replica `node0-a`, `node0-b`, `node1-a`, `node1-b`.

### Slide 12 — Kiểm thử tải lớn Locust: SINGLE vs CLUSTER (Biểu đồ) (0:50)
> Để định lượng lợi ích mở rộng ngang, nhóm dùng **Locust** từ Node 1 bắn hỗn hợp tải thực tế (70% suy luận `POST /api/predict` tạo `flow_id` ngẫu nhiên để không ăn gian dedup, 20% đọc Dashboard, 10% đọc schema) qua 3 mức **100, 300 và 500 người dùng đồng thời**.
>
> Nhìn vào biểu đồ có thể thấy sự khác biệt hoàn toàn: thông lượng tăng nhảy vọt **+89% đến +95%** (lên **271,2 RPS** ở 500 users), độ trễ p95 giảm mạnh **38% đến 52%** (cắt hơn một nửa từ 860 ms xuống 410 ms ở 100 users), và đặc biệt cột bên phải giữ **0,00% lỗi** trên toàn bộ **82.772 yêu cầu**.

### Slide 13 — Phân tích chuyên sâu Load Test & Phân bố tải `least_conn` (0:50)
> Đi sâu vào số liệu từng tuyến API ở đỉnh tải 500 users: riêng tuyến suy luận nặng `POST /api/predict` tăng tốc **1,96 lần** (từ 94,5 lên 185,5 RPS), còn tuyến đọc Dashboard `GET /api/detections` giữ p95 chỉ **62 ms** giúp giao diện vẫn mượt dù hệ thống đang chịu tải cao.
>
> Đáng chú ý, vì Locust chạy trên Node 1 chia sẻ một phần CPU, thuật toán **`least_conn`** của Nginx đã tự động điều phối khoảng **55% lưu lượng sang Node 0 và 45% sang Node 1** thay vì chia cứng 50/50 như round-robin. Nhờ vậy cụm 2 máy đạt **hiệu suất mở rộng 97,5%** và chịu bão hòa rất êm.

### Slide 14 — Thông điệp cốt lõi (Crown Jewel): DDP 1,00× vs Serving 1,95× (0:55)
> Đây là kết luận mà nhóm tâm đắc nhất của toàn bộ đồ án: **trên CÙNG một cặp 2 máy EC2 `m7i-flex.large`, cùng VPC và cùng mô hình MLP**, hai bài toán cho ra hai bức tranh mở rộng trái ngược hoàn toàn:
> - **Huấn luyện DDP đạt 1,00×** vì bản chất đồng bộ chặt, bị chi phí truyền thông và overhead mỗi bước lấn át.
> - **Phục vụ suy luận Cloud-Native đạt 1,95×** vì sau khi tách trạng thái sang Redis, các yêu cầu độc lập song song hóa gần như 100%.
>
> Bài học lớn nhất của môn Điện toán Đám mây ở đây là: **không áp dụng phân tán một cách mù quáng**, mà phải thiết kế kiến trúc khớp với bản chất tải theo Định luật Amdahl.

### Slide 15 — Kiến trúc AWS Production Multi-AZ cho 1.000–5.000 người dùng (0:45)
> Cuối cùng, nhóm mở rộng thiết kế lên quy mô sản phẩm **1.000 đến 5.000 người dùng** bằng các dịch vụ quản lý AWS Multi-AZ để loại bỏ hoàn toàn điểm lỗi đơn trên Node 0: thay Nginx bằng **ALB + WAF**, thay Mosquitto bằng **AWS IoT Core / MSK**, thay Redis đơn nút bằng **ElastiCache Multi-AZ**, lưu CSV vào **S3** và tự co giãn container bằng **ECS / Auto Scaling Group**.
>
> Từ mốc bão hòa đo được `135,6 RPS/nút`, áp biên an toàn 70% ta có năng lực thiết kế **95 RPS/nút**: 5.000 người dùng tiêu chuẩn cần 27–38 máy `m7i-flex.large`, nhưng nếu chuyển sang **`c7i.2xlarge`** chỉ còn 7–10 máy, và kết hợp **ONNX Runtime + micro-batching** cùng **EC2 Spot Instance** sẽ giảm thêm 60–70% chi phí vận hành.

---

## Phần 4 — Kết luận & Live Demo (Slide 16–18 · 2,0 phút + 3 phút Demo)

### Slide 16 — Tổng kết 4 kết quả đạt được & Kiểm thử tự động (0:45)
> Tóm lại, nhóm đã hoàn thành trọn vẹn 4 trụ cột: hạ tầng AWS an toàn trong Free plan, bộ thực nghiệm DDP 10 cấu hình + 3 seed chuẩn khoa học, cụm Cloud-Native 8 container đạt **1,95× RPS / 0% lỗi**, và toàn bộ mã nguồn được bảo vệ bởi bộ kiểm thử tự động **42 passed pytest cùng JS smoke test đạt 100% PASS**.

### Slide 17 — Hạn chế, Bài học AWS & Hướng phát triển (0:45)
> Nhóm thẳng thắn ghi nhận 3 hạn chế hiện tại: chưa có GPU/NCCL, tầng điều phối còn đặt trên Node 0 (SPOF) và server Python suy luận từng mẫu đơn lẻ. Các bài học vận hành quý giá như luôn Stop máy sau buổi làm việc để giữ credit, ghim `OMP_NUM_THREADS=1` và siết chặt Security Group là nền tảng để nhóm phát triển tiếp phiên bản Terraform Multi-AZ và ONNX Runtime trong tương lai.

### Slide 18 — Cảm ơn & Kịch bản Live Demo 3 bước (0:30 + 3:00 Demo)
> Em xin cảm ơn Thầy và các bạn đã lắng nghe. Sau đây nhóm xin trình diễn nhanh **Live Demo 3 bước** trực tiếp trên cụm 2 máy EC2: (1) kiểm tra Nginx xoay vòng đủ 4 replica qua `X-Served-By`, (2) bắn luồng MQTT realtime từ Node 1 lên Dashboard SSE, và (3) tải file CSV qua tính năng **Import New Dataset** trên giao diện. Kính mời Thầy đặt câu hỏi ạ!

---

## 5 Câu hỏi Phản biện Khó nhất & Đáp án Mẫu Sắc bén

### 1. "Tại sao chạy DDP 2 máy tới 4 vCPU mà speedup chỉ 1,00×? Có phải nhóm cài sai DDP không?"
- **Đáp án sắc bén:** Không hề cài sai — bằng chứng là ở bước validation ít đồng bộ, DDP đạt speedup **1,87×** và loss huấn luyện 2 máy trùng khớp 1 máy tới 3 chữ số thập phân (chênh `Val Macro-F1` 3 seed chỉ `0,0018`). Nguyên nhân nằm ở **Định luật Amdahl**: MLP chỉ 273K tham số nên phép tính mỗi bước quá ngắn (~30% thời gian), trong khi 548 lần All-Reduce 1,09 MB/epoch cùng bước Adam chiếm ~70% thời gian cố định. Khi nhóm tăng batch lên 512 (giảm nửa số bước đồng bộ), thời gian giảm ngay **33,5%** — khẳng định chính xác chẩn đoán communication/step overhead. *(Mở Slide 07 & Phụ lục B5 nếu Thầy hỏi thêm).*

### 2. "Tại sao cần Redis Pub/Sub cho Dashboard SSE? Sao không bật Sticky Session (`ip_hash`) trên Nginx cho đơn giản?"
- **Đáp án sắc bén:** Sticky Session chỉ ghim **người xem Dashboard** vào 1 container, nhưng **luồng cảm biến `POST /api/predict`** vẫn được Nginx `least_conn` rải đều sang cả 4 container trên 2 máy! Nếu không có Redis chia sẻ trạng thái và Pub/Sub `ids:events`, trình duyệt bám vào `node0-a` sẽ **mất 75% cảnh báo tấn công** xử lý ở 3 replica còn lại. Ngay trên Slide 11 ảnh (a), giao diện phục vụ bởi `node1-a` vẫn hiển thị tức thì cảnh báo vừa tính trên `node0-a` — đó chính là sức mạnh của kiến trúc Stateless + Redis Pub/Sub.

### 3. "Locust đạt 0% lỗi ở 500 users là do tải còn nhẹ hay do bị dedup/cache bỏ qua model AI?"
- **Đáp án sắc bén:** Không hề nhẹ và hoàn toàn không ăn gian cache. Trong `deploy/locustfile.py`, mọi request `POST /api/predict` đều sinh `flow_id` mới bằng `uuid4()`, ép 100% yêu cầu chạy đủ tiền xử lý + suy luận PyTorch MLP + ghi Redis. Hệ thống thực sự **đã vào vùng bão hòa CPU** (thông lượng phẳng quanh 271–277 RPS còn độ trễ p95 tăng tuyến tính 410 ms → 1,8 s → 3,1 s theo Định luật Little). Tỷ lệ lỗi `0,00%` trên 82.772 yêu cầu chứng minh cụm được cấu hình hàng đợi và timeout chuẩn để **bão hòa êm (graceful saturation)** không sập 502/504.

### 4. "Mở `ALLOW_WEB_IMPORT=1` trên cổng Web `:8001` có làm lộ lỗ hổng bảo mật không?"
- **Đáp án sắc bén:** Ngược lại, đây là giải pháp **tránh lộ bí mật lớn hơn**. Nếu để Nginx proxy `/api/dataset/import` sang cổng Ingest `:8002`, ta buộc phải ghi cứng chuỗi Bearer token 48 ký tự dạng plain-text trong file cấu hình Nginx. Giữ mặc định `ALLOW_WEB_IMPORT=0` khi chạy độc lập (pass 100% `test_web_demo.py` trả `405`) và chỉ bật riêng trong Docker phía sau SSH tunnel/ALB vừa giữ kín hoàn toàn Bearer token, vừa khóa cứng giới hạn `5 MB / 5.000 dòng` (`413`/`422`) để chống DoS bộ nhớ. Lên AWS Production sẽ gắn thêm Cognito/OIDC ngay tại ALB.

### 5. "Tầng Nginx, Redis, Mosquitto đều đang đặt trên Node 0 — nếu Node 0 sập thì hệ thống chết luôn phải không? Vậy thiết kế 5.000 users có khả thi về chi phí không?"
- **Đáp án sắc bén:** Đúng ạ, trong phạm vi 2 máy của gói AWS Free plan, tầng điều phối trên Node 0 là **SPOF** và nhóm đã ghi rõ ở Slide 17. Chính vì vậy ở Slide 15, kiến trúc Production Multi-AZ thay thế hoàn toàn bằng **ALB + AWS IoT Core + ElastiCache Multi-AZ + S3** để đạt HA không SPOF. Về chi phí, 27–38 máy `m7i-flex.large` là mốc ngoại suy bảo thủ từ Python `http.server` đơn lẻ; thực tế khi đổi sang **`c7i.2xlarge`** (giảm 4× số máy còn 7–10 máy), bật **ONNX Runtime + dynamic micro-batching** (vì chính MLP này chạy lô đạt tới **195.000 mẫu/giây** trên CPU!) và dùng **70% EC2 Spot + Auto Scaling**, chi phí giảm 60–70% và hoàn toàn khả thi.
