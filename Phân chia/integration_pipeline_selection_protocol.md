# Protocol chọn pipeline tích hợp cuối cùng

Ngày chốt: 2026-09-15

## Kết luận cốt lõi

Không được giả định rằng model có metric độc lập tốt nhất của từng track khi ghép lại sẽ tạo ra hệ thống tốt nhất. Lane F1, detection mAP và depth AbsRel chỉ dùng để sàng lọc ứng viên. Pipeline cuối phải được chọn bằng end-to-end benchmark theo mục tiêu collision warning.

Kết luận hợp lệ của đồ án là:

> Pipeline được chọn là pipeline tốt nhất trong các cấu hình đã đánh giá, trên dữ liệu, hardware, constraint và experimental protocol đã công bố.

Không tuyên bố đây là pipeline tốt nhất tuyệt đối trong mọi model hoặc mọi điều kiện.

## Vì sao standalone winner chưa chắc là system winner?

- Detector có mAP cao nhưng bounding box dao động theo thời gian có thể làm tracking, relative speed và TTC kém ổn định.
- Depth model có AbsRel tổng thể tốt nhưng sai nhiều trên vùng xe gần có thể làm giảm chất lượng cảnh báo nguy hiểm.
- Lane model có F1 cao nhưng nhận sai ego lane có thể tạo cảnh báo giả cho xe ở làn bên cạnh.
- Model chính xác hơn nhưng chậm hơn có thể làm giảm warning lead time hoặc khiến pipeline không còn real time.
- Lỗi từ lane, detection, tracking và depth có thể cộng dồn hoặc tương tác; các metric riêng lẻ cũng không cùng đơn vị để cộng trực tiếp.

UniAD mô tả chính vấn đề này: các task tuần tự được tối ưu riêng có thể gặp `accumulative errors` và `deficient task coordination`; hệ thống nên được đánh giá theo mục tiêu downstream cuối cùng.

## Quy trình sau khi ba track hoàn thành

### 1. Kiểm tra handoff

Mỗi model phải có:

- Checkpoint, config và exact command để tái lập.
- Paper, official repository, commit/tag và checkpoint provenance.
- Dataset/split manifest hash, seed, environment và hardware.
- Prediction theo shared output contract.
- Standalone metrics, latency, FPS và peak VRAM.
- Raw evaluator output và failure cases.

Không nhận model vào integration nếu output contract, units, coordinates hoặc split bị thay đổi riêng.

### 2. Benchmark và shortlist theo Pareto frontier

Standalone benchmark dùng để tạo shortlist, không trực tiếp quyết định pipeline cuối:

| Track | Metric sàng lọc chính |
|---|---|
| Lane | CULane F1, scenario F1, FPS, p95 latency, VRAM |
| Detection | mAP50-95, per-class recall, FPS, p95 latency, VRAM |
| Tracking | Track continuity, ID switches và HOTA/IDF1 khi có ground truth phù hợp |
| Depth | AbsRel, RMSE, object-region distance MAE, FPS, p95 latency, VRAM |

Mỗi track nên giữ 2-3 ứng viên đại diện:

- `Accuracy`: accuracy độc lập tốt nhất.
- `Fast`: nhanh nhất nhưng vẫn đạt ngưỡng chất lượng tối thiểu.
- `Balanced`: nằm trên accuracy-latency Pareto frontier.

Một model bị model khác vượt đồng thời về accuracy, latency và VRAM có thể bị loại, trừ khi có bằng chứng về lợi thế downstream hoặc temporal stability.

### 3. Ghép các tổ hợp trên integration validation

Toàn bộ baseline hiện tại tạo tối đa:

```text
5 lane models x 3 detectors x 3 depth models = 45 combinations
```

ByteTrack và TTC/risk logic được giữ cố định trong vòng so sánh đầu để tránh thêm biến gây nhiễu. Nếu chỉ giữ hai ứng viên mỗi track thì còn tám tổ hợp chính.

Để tiết kiệm tài nguyên, mỗi model chạy inference một lần và xuất artifact chuẩn hóa. Integration evaluator ghép lane, detection/tracking và depth prediction theo `frame_id` và timestamp, sau đó chạy TTC/risk logic offline. Cách này cho phép đánh giá nhiều tổ hợp mà không cần chạy lại neural network cho từng tổ hợp.

### 4. Định nghĩa pipeline "tốt nhất"

Pipeline không được chọn bằng tổng tùy ý của F1, mAP và AbsRel. Thứ tự ưu tiên của mục tiêu cuối là:

1. Giảm `missed-danger rate`.
2. Tăng dangerous-event recall tại mức false alarm đã khóa.
3. Tăng warning lead time.
4. Giảm TTC MAE và object-distance MAE.
5. Thỏa real-time latency và giới hạn 8 GB VRAM trên laptop RTX 4060.

Có thể biểu diễn tiêu chí lựa chọn như sau:

```text
maximize: dangerous-event recall
subject to:
  false alarms per minute <= predefined threshold
  p95 end-to-end latency <= frame-time budget
  peak VRAM <= 8 GB
```

Threshold cảnh báo và giới hạn false alarm phải được chọn trên integration validation rồi khóa trước khi chạy integration test.

### 5. Các stack bắt buộc phải báo cáo

- `Fast`: ưu tiên tốc độ.
- `Accurate`: ghép các standalone accuracy winners.
- `Balanced`: lựa chọn trên accuracy-latency Pareto frontier.
- `Proposed`: tổ hợp được chọn bằng downstream integration validation.
- `Oracle`: dùng ground truth tại một hoặc nhiều stage để đo upper bound và bottleneck.

`Accurate` và `Proposed` có thể khác nhau. Đây chính là bằng chứng rằng local optimum không nhất thiết tạo thành system optimum.

### 6. Component-swap ablation

Giữ hai component cố định và chỉ thay component còn lại:

```text
LaneATT + YOLOv10s + Depth Anything V2
CLRNet  + YOLOv10s + Depth Anything V2
```

Lặp lại cho lane, detector và depth. Báo thay đổi của downstream metrics, không chỉ metric của component. Khi đủ số sample, dùng paired bootstrap theo clip/scenario để báo 95% confidence interval.

### 7. Oracle substitution

| Thí nghiệm | Mục đích |
|---|---|
| GT lane + các component predicted còn lại | Đo headroom và ảnh hưởng của lane |
| GT boxes/tracks + các component predicted còn lại | Đo headroom của detection/tracking |
| GT metric depth + các component predicted còn lại | Đo headroom của depth |
| Toàn bộ ground truth | Upper bound của TTC/risk logic |

Nếu thay một component bằng ground truth tạo cải thiện downstream lớn nhất, component đó là bottleneck ưu tiên để cải tiến.

### 8. Đo runtime thật cho finalist

Cached predictions chỉ dùng để so sánh correctness. Khoảng 3-5 finalist phải được replay end-to-end trên RTX 4060 laptop để đo:

- End-to-end FPS.
- Preprocess, inference, postprocess và total p95 latency.
- Peak VRAM.
- GPU contention và data-transfer overhead.
- Độ ổn định trên video dài.

Không được cộng latency độc lập của từng track rồi coi đó là latency pipeline thực tế.

### 9. Khóa test set

```text
Module train/validation
        -> standalone shortlist
Integration validation
        -> compare combinations, tune TTC/risk thresholds
        -> select and freeze Fast/Accurate/Balanced/Proposed
Integration test
        -> final evaluation only
```

Không thử tất cả tổ hợp trên integration test rồi chọn winner vì như vậy test set đã trở thành validation set và kết quả bị selection bias. Split video phải theo sequence/clip, không random frame gây temporal leakage.

## Vai trò của CARLA và dashcam

- CARLA cung cấp controlled scenarios, GT depth, object pose/velocity, collision event và khả năng replay cùng seed. Đây là nguồn chính để đánh giá định lượng end-to-end TTC/risk.
- Dashcam thật dùng để kiểm tra domain generalization, qualitative failure cases và real-time demo.
- Không báo TTC accuracy định lượng trên dashcam nếu không có ground truth hoặc quy trình annotation/calibration đáng tin cậy.

## Câu trả lời ngắn trước hội đồng

> Nhóm em không giả định local optimum của từng module sẽ tạo thành global optimum. Các metric như lane F1, detection mAP và depth AbsRel chỉ dùng để shortlist model. Sau đó nhóm ghép các ứng viên, đánh giá trên cùng integration validation bằng dangerous-event recall, missed-danger rate, false alarms, TTC error, warning lead time và latency. Nhóm còn làm component-swap ablation và thay từng module bằng ground truth để đo error propagation và bottleneck. Khi đã chọn và khóa pipeline, nhóm mới chạy một lần trên integration test chưa dùng để tuning. Vì vậy, nhóm chỉ kết luận đây là pipeline tốt nhất trong các cấu hình đã đánh giá dưới cùng protocol và hardware.

## Paper và nguồn phương pháp

1. Hu et al., **Planning-Oriented Autonomous Driving (UniAD)**, CVPR 2023. Paper nêu rủi ro `accumulative errors` và `deficient task coordination` khi tối ưu các task riêng, đồng thời định hướng toàn pipeline theo downstream goal.  
   https://openaccess.thecvf.com/content/CVPR2023/html/Hu_Planning-Oriented_Autonomous_Driving_CVPR_2023_paper.html
2. Dosovitskiy et al., **CARLA: An Open Urban Driving Simulator**, CoRL 2017. Paper dùng controlled scenarios có độ khó tăng dần để đánh giá và so sánh các autonomous-driving approaches.  
   https://proceedings.mlr.press/v78/dosovitskiy17a.html
3. Luiten et al., **HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking**, IJCV 2021. Dùng khi cần đánh giá đồng thời detection và temporal association của tracking.  
   https://arxiv.org/abs/2009.07736
