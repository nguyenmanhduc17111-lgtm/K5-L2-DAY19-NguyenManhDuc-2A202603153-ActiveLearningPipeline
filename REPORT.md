# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO), dùng chung cho baseline và mọi vòng. Train bằng notebook của lab chạy trên Kaggle (GPU T4), giữ nguyên cấu hình 50 epoch, imgsz 640, `freeze=23`, `ultralytics==8.4.215`. Chỉ đổi thư mục làm việc sang `/kaggle/working` và ô tải ZIP.
- **Số ảnh test và số box theo từng lớp** 30 ảnh từ 3 đoạn ghi R04, R05, R06 (10 ảnh mỗi đoạn). Tổng 120 box: `car` 97, `truck` 10, `pedestrian` 13.
- **Cách em chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42`, giữ nguyên danh sách gợi ý. Danh sách trải đều 7 đoạn ghi của pool (R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh) và các ảnh cùng đoạn cách nhau ít nhất 3 giây. Lý do: tập train đầu cần nhiều bối cảnh (đường, ánh sáng, mật độ xe) nhất có thể thay vì nhiều khung gần giống nhau trong một đoạn.
- **Quy ước em tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không thêm quy ước ngoài guideline. Các ca khó đều xử lý theo bảng mục 3 của guideline: xe bị che nhiều chỉ gán khi còn nhận ra lớp, thùng xe tải gắn liền khung được tính vào box `truck`, rơ-moóc không gán, người đang đạp xe không gán.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.601 | 0.816 | 0.667 | 0.734 | 0.775 | 0.343 | 0.687 |
| round0 | 20 | 0.632 | 0.884 | 0.700 | 0.781 | 0.851 | 0.338 | 0.707 |
| round1 | 35 | 0.626 | 0.851 | 0.717 | 0.778 | 0.847 | 0.415 | 0.615 |
| round2 | 50 | 0.666 | 0.853 | 0.725 | 0.784 | 0.850 | 0.377 | 0.771 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 51 / 17 / 2 / 4 / 7 | `d19_097` (0,957), `d19_060` (0,939), `d19_085` (0,903; 14 box ứng viên). Ảnh đông xe, nhiều xe nhỏ ở xa và xe đỗ chồng nhau nên độ tin cậy nhiều box nằm gần 0,5. 2 lần đổi lớp cho thấy model còn lẫn `car`/`truck`. |
| round2 | 15 / 15 | 27 / 12 / 0 / 5 / 6 | `d19_129` (0,829; 10 box ứng viên), `d19_188` (0,773), `d19_229` (0,751). Điểm bất định thấp hơn vòng 1, model chắc hơn với `car`. Phần phải sửa chủ yếu là thêm vật bị sót (5) và xóa box thừa (6), không còn đổi lớp. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) mAP50 tăng từ 0,601 (baseline) lên 0,666 (round2), tức +0,065. `car` tăng 0,775 → 0,850 (+0,075), recall 0,70 → 0,80. `pedestrian` tăng 0,687 → 0,771 (+0,084) nhưng dao động mạnh giữa các vòng (0,707 → 0,615 → 0,771). `truck` gần như không cải thiện: 0,343 → 0,377, recall chỉ 3/10 ở round2. mAP50 giảm nhẹ ở round1 (0,632 → 0,626) do `pedestrian` giảm, dù `truck` tăng.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `car` cải thiện ổn định nhất vì chiếm phần lớn nhãn train (147 box qua 3 vòng) và đã hội tụ từ round0. `pedestrian` có mức tăng cuối cao nhất nhưng chỉ 13 box test, nên 1–2 box đúng/sai đổi AP50 vài phần trăm. `truck` kém nhất: chỉ 7 box train qua 3 vòng và 10 box test, model hay nhận truck thành `car`. Ở round2 có 0 FP mang nhãn `truck` nhưng 7 FN.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - *Bỏ sót:* `d19_266` (round2) bỏ sót 3 `pedestrian` (cao 44, 24, 16 px) và 1 `car` cao 57 px. Giả thuyết: người đứng gần nhau hoặc gần xe, vùng ảnh tối và tập train chỉ có 13 box `pedestrian`. Ở `d19_214`, `d19_024`, `d19_253` nhiều `car` bị sót có chiều cao 16–18 px, sát ngưỡng gán nhãn, nên model ít học được xe rất nhỏ.
  - *Nhận nhầm:* `d19_220` (round2) dự đoán `car` @0,79 trùng gần khít (IoU 0,98) với một `truck` cao 46 px. `d19_070` cũng vậy (`car` @0,49, IoU 0,92 với `truck`). Giả thuyết: rất ít ví dụ `truck` trong tập train, và các xe tải nhỏ (pickup có thùng chuyên dụng, van thân kín) trông giống `car`. Đây là lỗi sai lớp chứ không phải sai vị trí box.
- Ảnh model chọn khác gì so với ảnh em tự chọn ở vòng 0? Vòng 0 chọn đều theo đoạn ghi (7 đoạn). Model dồn lựa chọn vào các đoạn nó dự đoán kém: round1 lấy 4 ảnh mỗi đoạn R03, R07, R08; round2 lấy 4 ảnh R01, 3 ảnh mỗi đoạn R03, R07, R10. Ảnh model chọn thường đông vật và có nhiều box ứng viên (5–14 box), nên mỗi ảnh có nhiều nhãn hơn nhưng cũng tốn công soát hơn. Số box thêm/xóa (4/7 rồi 5/6) cho thấy pre-label vẫn sót và thừa, cần ẩn box để rà cả ảnh.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách em diễn giải kết quả như thế nào? Bộ test chỉ có 10 `truck` và 13 `pedestrian`, nên AP50 của hai lớp này nhạy với 1–2 box. Ví dụ mức giảm `pedestrian` 0,707 → 0,615 ở round1 có thể chỉ là nhiễu chứ không phải model kém đi. Ba đoạn ghi test (R04–R06) không xuất hiện trong pool, nên kết quả đo khả năng tổng quát sang đoạn mới, nhưng chỉ trên 3 bối cảnh. Mỗi vòng train một lần với một seed, nên chênh lệch ±0,01–0,03 mAP50 giữa các vòng chưa đủ để kết luận active learning tốt hơn chọn ngẫu nhiên. Không có nhóm đối chứng chọn ngẫu nhiên cùng số ảnh.
- Em dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng ở round2 (vòng bắt buộc cuối) vì đã đủ yêu cầu rubric. Vòng 3 là tự chọn và `selections/round3.txt` đã được giữ trong repo. Nếu có thêm hai giờ: (1) làm round3 và ưu tiên ảnh có `truck` để bù lớp thiếu nhãn nhất; (2) chạy một nhánh đối chứng chọn ngẫu nhiên cùng 50 ảnh để so với active learning; (3) train lại mỗi vòng với 2–3 seed để ước lượng độ dao động của mAP50.
