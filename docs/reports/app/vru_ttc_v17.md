# Amendment 17 (G2): luật TTC riêng cho VRU, kết quả NO-GO ở bước offline

Đăng ký: `app_fps_protocol_v1.json` amendment_17 (commit 8bdaebe), trước khi có số.
- Replay: `scripts/phone/vru_rules_replay.py` (+ `tests/phone/test_vru_rules_replay.py`, 4 passed) chạy trên run phone KITTI `D15on40_` (16 clip, on40).
- Chấm bằng `kitti_replay_score.py`. Kết quả ở `D:/FA26AI71_d4/out/amend17/vru_offline.json`.

| biến thể | FCW P | FCW R | cảnh báo sai/phút | bỏ lỡ / sự kiện | CI ΔF1 so với base |
|---|---|---|---|---|---|
| base (cùng hàm level) | 0.614 | 0.636 | 1.052 | 2 / 10 | — |
| V1 VRU kéo dài ≥ 3 frame | 0.638 | 0.609 | **0.935** | 2 / 10 | [−0.067; +0.043] |
| V2 TTC VRU từ độ dốc range v2m | 0.618 | 0.618 | 1.052 | 2 / 10 | [−0.103; +0.067] |
| V3 VRU tiếp cận ≥ 1.5 m/s | 0.614 | 0.636 | 1.052 | 2 / 10 | [0; 0] (không đổi gì) |

Áp gate (cảnh báo sai ≤ 1.0 /phút hoặc giảm ≥ 25 %; recall ≥ 0.70; số bị bỏ lỡ không tăng):
- V1 đạt điều kiện cảnh báo sai (0.935), nhưng recall 0.609 < 0.70. Thấp hơn 13 %, vượt mức 5 % của 12c.
- V2 trượt cả hai điều kiện. V3 trượt, và không thay đổi gì.

**Không ứng viên nào qua, nên dừng G2 theo luật.** Không port, không chạy phone, không ABBA. App không đổi.

Hạn chế và bài học:
- Hàm level offline (`v13_replay.level_of`: không hysteresis, dùng ttc_s đã log) ở chính base cũng chỉ có recall 0.636 và 1.05 cảnh báo sai/phút. App thật trên cùng run đạt 0.709 và 1.64.
- Tức là replay offline lệch so với logic cảnh báo của app (hysteresis của TtcEkfH, cách gate xử lý history). Gate recall tuyệt đối ≥ 0.70 vì thế gần như không thể qua ở bước offline.
- Lần sau nên làm một mirror Python của đúng logic level trong app (TtcEkfH + TtcHysteresis + TtcGate), kiểm hợp lệ bằng cách tái tạo đúng các onset mà app đã log, rồi mới so ứng viên. Hoặc đặt gate recall theo dạng tương đối so với base.
- Trong các ứng viên đã thử, chỉ V1 (persistence) có tác dụng giảm cảnh báo sai (−11 %), nhưng phải trả bằng recall.
