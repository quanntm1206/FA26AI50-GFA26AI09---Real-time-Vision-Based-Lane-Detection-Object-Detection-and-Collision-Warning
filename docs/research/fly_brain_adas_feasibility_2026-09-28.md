# Khả thi áp dụng mô hình não ruồi cho đồ án ADAS

> **Ngày kiểm tra nguồn:** 2026-09-28  
> **Phạm vi:** lane detection, object detection/tracking, metric depth/TTC, collision warning và Android A73 runtime.  
> **Kết luận ngắn:** không nhúng mô phỏng toàn bộ não ruồi vào sản phẩm. Phần có giá trị nhất là mạch `EMD-LPLC2-GF` phát hiện looming, dùng như cue phụ kiểm chứng TTC/collision warning.

## 1. Có thật sự là “mô phỏng não ruồi” không?

Có, nhưng cần tách bốn mức khác nhau:

| Mức | Hiện trạng | Diễn giải đúng |
|---|---|---|
| Connectome | Peer-reviewed | FlyWire công bố sơ đồ dây nối toàn bộ não ruồi cái trưởng thành với `139,255` neuron và khoảng `50 million` chemical synapses. Đây là wiring diagram, chưa phải bản sao chức năng hoàn chỉnh. |
| Whole-brain circuit model | Peer-reviewed | Shiu et al. tạo mô hình leaky-integrate-and-fire từ connectivity và neurotransmitter identity; mô hình dự đoán được một số sensorimotor transformation cho feeding/grooming. |
| Connectome-constrained visual model | Peer-reviewed | Lappalainen et al. dùng connectivity của `64` cell types trong optic lobe, sau đó tối ưu tham số bằng deep learning để phát hiện motion. Đây là mô hình một subsystem, không phải general vision model. |
| Embodied virtual fly | Demo/preprint | Eon nối LIF brain model với NeuroMechFly/MuJoCo. FlyGM dùng connectome như graph prior rồi imitation learning + PPO để điều khiển walking/turning/flight. Cả hai không chứng minh một bản sao sinh học trung thực có đầy đủ tri giác, learning và motor hierarchy. |

### Giới hạn quan trọng của demo Eon

Chính nhóm Eon công bố các hạn chế sau:

- connectome không bao gồm đầy đủ motor neurons/body wiring;
- descending outputs được chuyển thành low-dimensional motor commands thay vì đi qua toàn bộ motor hierarchy sinh học;
- walking dùng các NeuroMechFly controllers đã được huấn luyện/chỉnh sửa;
- visual activation trong demo hiện chưa ảnh hưởng đáng kể đến behavioral outputs;
- LIF model chưa có plasticity nên không học long-term memory;
- vòng brain-body sync `15 ms`, nhưng nhóm cũng nói mức này có thể quá chậm cho một số behavior.

Vì vậy, cách gọi an toàn là **connectome-constrained embodied simulation**, không coi là bản sao hoàn chỉnh của một con ruồi.

## 2. Mức độ phù hợp với từng module ADAS

| Module hiện tại | Có nên dùng? | Quyết định |
|---|---:|---|
| Object detection YOLO + ByteTrack | Không thay thế | Fly brain models không xuất class/bounding-box theo BDD100K contract. Giữ detector/tracker đã freeze. |
| Lane geometry CLRNet/LaneATT/UFLD | Không thay thế | Optic-lobe/connectome models không giải bài toán lane topology/CULane coordinates. |
| Legal semantics solid/dashed/QCVN | Không | Connectome không chứa Vietnam road-law semantics. Giữ human-approved labels + H0/H0-T sidecar. |
| Metric depth/calibration | Không | Looming là angular expansion, không tự tạo metric scale. Intrinsic/extrinsic và ground-control vẫn bắt buộc. |
| TTC/collision warning | **Có, dạng auxiliary cue** | Thêm lightweight looming detector, không thay `distance-history TTC`. Dùng cho cross-check, fast pre-warning và fail-safe khi depth tạm thời unreliable. |
| Temporal risk gating | Có một phần | Học population voting, nonlinear integration và temporal accumulation; không cần mô phỏng `139k` neuron. |
| Android A73 runtime | Full brain: không; tiny looming: có thể | FlyGM được train trên A100 `80 GB` và tự báo tốn compute/memory hơn MLP. Tiny low-resolution sidecar mới phù hợp target p95 `<200 ms`. |
| CARLA/KITTI/CCD evaluation | Có | Dùng để đánh giá cue/fusion; NeuroMechFly không thay CARLA vì nó mô phỏng cơ thể ruồi, không phải giao thông. |

## 3. Ý tưởng có ROI cao nhất: looming sidecar

### Kiến trúc đề xuất

```text
camera frames
  -> low-resolution luminance (khởi đầu 200x150)
  -> correlation EMD / cardinal motion responses
  -> LPLC2-like radial-expansion population voting
  -> GF-like nonlinear temporal accumulator
  -> looming_score + angular_expansion + confidence
  -> ego-path/track association
  -> fusion with metric/geometric TTC
  -> safe | caution | warning | unknown
```

Không được đổi `ttc_seconds` contract. Output sidecar nên là:

```json
{
  "looming_score": 0.0,
  "looming_confidence": 0.0,
  "angular_expansion_rate": null,
  "track_id": null,
  "in_ego_path": false,
  "reason": "insufficient_temporal_evidence"
}
```

### Fusion an toàn

- `metric TTC warning + looming high`: tăng confidence, nhưng không thay ngưỡng TTC đã khóa.
- `metric TTC null + looming high`: chỉ phát qualitative rapid-approach cue; không hiển thị giây/khoảng cách.
- `metric TTC warning + looming low`: giữ warning nếu distance/emergency gate pass; ghi cue disagreement để audit.
- `looming high nhưng object ngoài ego path`: không phát forward-collision warning.
- camera rotation, remount, blur hoặc frame timestamp invalid: output `unknown`, không stale warning.

## 4. Research-gap ledger

| Câu hỏi | Trạng thái | Quyết định |
|---|---|---|
| Connectome toàn não có tốt hơn architecture thông thường cho ADAS perception? | Chưa có evidence | Không dùng cho detector/lane/depth. FlyGM chỉ chứng minh locomotion simulation và là preprint. |
| Fly-inspired looming có giúp collision warning? | Plausible, evidence vừa | Paper peer-reviewed cho virtual robot, nhưng chưa test high-speed collision và chưa có ADAS benchmark. Cần controlled ablation. |
| Có thể chạy trên A73? | Chưa biết | Chỉ prototype low-resolution. Gate bằng latency, thermal và battery; không suy diễn từ simulation PC. |
| Global looming hay per-track looming? | Contested | Benchmark cả hai. Per-track có khả năng giảm ego-motion/irrelevant-object false alarms nhưng phụ thuộc detector/tracker. |
| Looming score có thể đổi thành TTC giây? | Không an toàn nếu chưa calibrate | Chỉ cho numeric TTC nếu CARLA/KITTI-timebase calibration và validation pass; mặc định dùng qualitative cue. |
| Có thể copy implementation của paper? | Rủi ro license | Repo MATLAB của EMD-LPLC2-GF không khai báo license trong GitHub metadata. Chỉ dùng paper làm specification và clean-room reimplement, hoặc xin phép tác giả. |
| Có nên nhúng Eon whole-brain code? | Không | Repo hiện khai báo GPL-2.0 và không phù hợp mobile runtime/scope. Chỉ dùng làm research reference/offline benchmark nếu cần. |

## 5. Roadmap thí nghiệm

### Phase F0 — Paper reproduction, offline only

Thời gian ước tính: `1–2 ngày`.

1. Viết clean-room Python implementation của EMD, four-direction LPLC2 voting và GF accumulator.
2. Tạo synthetic looming/translation/rotation/brightness-change fixtures.
3. So sánh với optical-flow divergence baseline cùng input `200x150`.
4. Khóa output contract với `unknown` và reason codes.

Gate:

- radial expansion response cao hơn translation/rotation control;
- không phát warning chỉ do global brightness flicker;
- deterministic tests pass;
- không copy source không có license.

### Phase F1 — Offline ADAS ablation

Thời gian ước tính: `2–4 ngày`.

Chạy bốn variant:

| Run | TTC hiện tại | Looming | Fusion |
|---|---:|---:|---:|
| B0 | có | không | không |
| B1 | không | global | không |
| B2 | không | per-track + ego path | không |
| B3 | có | per-track + ego path | conservative gate |

Dữ liệu sẵn có:

- CARLA: oracle collision geometry/TTC và controlled camera motion;
- KITTI Tracking: object tracks, nhưng phải tôn trọng timebase limitation;
- CCD: accident-warning stress test, không coi là metric TTC ground truth;
- integration replay: cùng frame cho detector, lane, range và risk.

Metrics:

- dangerous-event recall, missed-danger rate;
- false warnings/minute;
- warning lead time;
- precision/recall theo `in_ego_path`;
- cue disagreement rate;
- latency mean/p50/p95, peak RAM/VRAM;
- day/night, textureless, glare, curve, camera-yaw subgroup.

Go/no-go:

- B3 phải giảm missed-danger hoặc tăng lead time mà không làm false-warning rate tăng quá `10%` tương đối so với B0;
- không chọn bằng sealed test;
- báo cáo raw per-sequence results, không chỉ mean.

### Phase F2 — A73 sidecar benchmark

Chỉ bắt đầu nếu F1 pass.

- Chạy `15–30 Hz` trên low-resolution luminance stream hoặc track crops.
- Mục tiêu không phá vỡ `capture_to_warning_p95_ms < 200` của Android MVP.
- Chạy `3 x 30 min` thermal benchmark và `120 min` soak.
- So sánh CPU scalar, vectorized/NEON-compatible và nếu cần tiny ONNX implementation.
- Khi stale frame, camera-contract mismatch hoặc thermal overload: fail closed.

### Phase F3 — Optional research novelty

Không đưa vào core deadline.

- Dùng sparse connectome topology như inductive prior cho một risk-policy graph nhỏ.
- So sánh cùng parameter/compute budget với MLP, random graph và degree-preserving rewired graph.
- Distill sang tiny student trước mobile deployment.
- Chỉ giữ nếu có lợi ích ngoài novelty: sample efficiency, robustness hoặc interpretability.

## 6. Khuyến nghị cuối

1. **Nên làm:** `F0 -> F1` cho fly-inspired looming detector như một auxiliary collision cue.
2. **Chưa nên làm:** full FlyWire/Eon/FlyGM runtime trên Samsung A73.
3. **Không nên làm:** thay detector, lane model, metric depth, calibration hoặc QCVN semantics bằng mô hình não ruồi.
4. **Research positioning hợp lý:** “bio-inspired looming cue fused with calibrated object TTC”, không tuyên bố “ADAS chạy bằng não ruồi”.

Mức evidence cho khuyến nghị `F0/F1`: **moderate**. Có peer-reviewed circuit/model evidence và virtual-robot result, nhưng chưa có reproduction trên road-driving benchmark, high-speed collision hoặc A73.

## 7. Nguồn

1. Dorkenwald et al., **Neuronal wiring diagram of an adult brain**, Nature 2024: https://doi.org/10.1038/s41586-024-07558-y
2. Shiu et al., **A Drosophila computational brain model reveals sensorimotor processing**, Nature 2024: https://doi.org/10.1038/s41586-024-07763-9
3. Lappalainen et al., **Connectome-constrained networks predict neural activity across the fly visual system**, Nature 2024: https://doi.org/10.1038/s41586-024-07939-3
4. Wang-Chen et al., **NeuroMechFly v2: simulating embodied sensorimotor control in adult Drosophila**, Nature Methods 2024: https://doi.org/10.1038/s41592-024-02497-y
5. NeuroMechFly/FlyGym current documentation: https://neuromechfly.org/
6. Zhao et al., **A fly inspired solution to looming detection for collision avoidance**, iScience 2023: https://doi.org/10.1016/j.isci.2023.106337
7. Open full text for the looming paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC10073940/
8. Associated EMD-LPLC2-GF code repository; GitHub metadata had no declared license when checked: https://github.com/zhaojunyu01/EMD-LPLC2-GF-model
9. Jin et al., **Whole-Brain Connectomic Graph Model Enables Whole-Body Locomotion Control in Fruit Fly**, arXiv v3, 2026: https://arxiv.org/abs/2602.17997v3
10. Eon announcement and stated limitations: https://eon.systems/updates/weve-uploaded-a-fruit-fly
11. Eon technical integration note: https://eon.systems/updates/embodied-brain-emulation
12. Eon whole-brain LIF repository; GitHub metadata declared GPL-2.0 when checked: https://github.com/eonsystemspbc/fly-brain
13. FlyBrainLab executable-circuit platform: https://flybrainlab.github.io/FlyBrainLabWeb/

