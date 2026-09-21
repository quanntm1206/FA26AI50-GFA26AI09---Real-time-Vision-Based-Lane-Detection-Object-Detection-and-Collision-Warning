# Vietnam P.121 acquisition and annotation plan

Ngày lập: 18/09/2026

## 1. Vì sao phải tự xây dựng tập P.121

Audit MTSD và ba nguồn Vietnamese traffic-sign trên Kaggle chưa cung cấp ảnh Việt Nam có đủ `bbox + distance_value_m` để đánh giá. Số mẫu đạt chuẩn hiện là `0/250`.

P.121 phải được nhận diện theo QCVN 41:2024/BGTVT, Phụ lục B, mục B.21: biển tròn viền đỏ, hai xe và trị số khoảng cách tối thiểu tính bằng mét. Không được nhầm với P.125/P.126 cấm vượt hoặc các biển hạn chế trọng lượng.

## 2. Mục tiêu dữ liệu

| Split | Số ảnh thật Việt Nam | Mục đích |
|---|---:|---|
| Train | 150 | Fine-tune/domain adaptation |
| Validation | 50 | Chọn threshold/config, không dùng để train |
| Test | 50 | Final held-out benchmark |
| Tổng | 250 | Bbox + trị số đọc được |

Synthetic P.121 khoảng 1.200 ảnh chỉ được thêm vào train sau khi GVHD chấp thuận. Synthetic không được xuất hiện trong validation/test.

## 3. Nguồn được chấp nhận

- Ảnh/video do nhóm hoặc GVHD tự quay và xác nhận được phép dùng.
- Ảnh do người đóng góp cung cấp, có consent và provenance record.
- Nguồn public có license cho phép nghiên cứu/redistribution và giữ được URL, tác giả, license, ngày tải, checksum.
- Synthetic do nhóm tạo từ template hợp pháp, chỉ dùng cho train và gắn `source_type=synthetic`.

Không dùng Google Images, video/Street View không rõ quyền, ảnh bị xóa metadata provenance, hoặc nội dung lấy qua session/cookie của người khác.

## 4. Điều kiện nhận một ảnh

Ảnh chỉ được tính vào mục tiêu 250 khi:

1. Bối cảnh được xác minh là Việt Nam hoặc có provenance Việt Nam đáng tin cậy.
2. P.121 nhìn thấy đủ để đặt bbox chính xác.
3. Trị số trên biển đọc được bởi hai annotator độc lập.
4. Không phải ảnh synthetic, ảnh tăng cường hoặc bản sao của ảnh khác.
5. Không có vấn đề bản quyền/consent chưa giải quyết.

Ảnh P.121 có trị số không đọc được có thể giữ cho detection training với `distance_value_m=null`, nhưng không tính vào 250 và không vào numeric validation/test.

## 5. Annotation contract

Mỗi sign instance cần các trường:

```json
{
  "image_id": "stable-id",
  "bbox_xyxy": [0, 0, 0, 0],
  "sign_type": "P.121",
  "distance_value_m": 55,
  "value_legible": true,
  "occluded": false,
  "truncated": false,
  "source_type": "real",
  "source_id": "source-or-video-id",
  "location_group": "road-segment-id",
  "annotator_id": "human-id",
  "review_status": "pending"
}
```

Quy ước bắt buộc:

- `bbox_xyxy` dùng pixel coordinates trong ảnh gốc.
- `distance_value_m` là số nguyên mét; không suy ra từ tốc độ xe.
- Trị số không đọc được phải là `null`, không dùng `-1`.
- Không tự gán `55` chỉ vì xe chạy trong khoảng 60-80 km/h; P.121 dùng đúng trị số in trên biển.
- `source_id` và `location_group` được dùng để chống leakage.

## 6. Split và chống leakage

- Split theo `source_id + location_group`, không random theo từng frame.
- Frame liền kề trong cùng video/đoạn đường chỉ thuộc một split.
- Exact hash và perceptual hash phải được kiểm trước khi khóa split.
- Validation/test chỉ chứa ảnh thật, trị số đọc được và đã double-label.
- Test được niêm phong; không xem để tune threshold hoặc chọn checkpoint.

## 7. QA annotation

- Pilot: 100 ảnh P.121 trước khi gán nhãn full.
- Double-label 20% train và 100% validation/test.
- Người thứ ba xử lý mọi disagreement; AI/subagent không được tính là human reviewer độc lập.
- Mục tiêu agreement tối thiểu 95% cho bbox acceptance, `sign_type` và `distance_value_m`.
- Nếu Cohen's kappa cho nhãn phân loại dưới 0,80, dừng và sửa guideline trước khi tiếp tục.

## 8. Definition of Done

- Có 250 ảnh thật hợp lệ, split 150/50/50 và không leakage.
- Mỗi ảnh có provenance, license/consent status và SHA-256.
- Validation/test được hai người gán nhãn và một người adjudicate khi cần.
- Dataset validator pass: bbox bounds, required fields, duplicates, split overlap và numeric-value rules.
- Có `dataset_card.md`, `annotation_guideline.md`, manifest JSONL và audit report.
- GVHD chấp thuận cách dùng public pretraining, synthetic-train-only và quy mô 250 ảnh.

## 9. Bằng chứng

- QCVN 41:2024/BGTVT: https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/11/51-bgtvt-kem.pdf
- Thông tư 38/2024/TT-BGTVT: https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/11/38-bgtvt.pdf
- Dataset audit: `docs/research/dataset_source_audit_2026-09-17.md`

