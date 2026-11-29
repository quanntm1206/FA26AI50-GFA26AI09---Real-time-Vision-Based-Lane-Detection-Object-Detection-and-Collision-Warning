# Clip side-by-side, amendment 75 (A73, 6 đoạn đã chạy trên phone)

Mỗi panel là cùng một frame của `LaneTeach_<seg>.mp4`, vẽ lại từ log của chính hệ đó (`tracks.csv`, các dòng lead).
Không có hệ nào chạy detect lại ở đây. Clip cho thấy đúng những gì mỗi hệ đã ghi lúc chạy.

- **Hộp:** trắng = mức 0, cam = mức 1, đỏ = mức 2. Có viền màu quanh panel khi hệ đang cảnh báo.
- **Đầu panel:** tên hệ, mức cảnh báo, TTC, khoảng cách.
- **openpilot / flowpilot:** chỉ ghi khoảng cách / tốc độ của xe trước, không ghi box, nên chỉ có dòng chữ.
- **Góc dưới phải:** mã đoạn và thời điểm trong video.

| Nhóm (tiền tố file) | Panel | Nguồn log |
|---|---|---|
| `ourspc_vs_oursphone` | OURS_PC, OURS_PHONE | OURS replay PC + lượt OURS trên phone (amendment 74) |
| `pc_tierB_same_rule` | OURS_PC, LYNE_B, VCA_B, SDI_B | Tier B: detection/khoảng cách của từng hệ, đi qua cùng luật cảnh báo của OURS |
| `pc_native` | OURS_PC, LYNE_A, VCA_A, OADAS_A, OPENPILOT, FLOWPILOT | Tier A: model + luật cảnh báo gốc của từng hệ, kèm openpilot / flowpilot |
| `phone_vs_phone` | OURS_PHONE, NAIVE_PHONE, LYNE_PHONE | Trên A73: 74 (OURS, NAIVE) + 75c (Lyne L1 chạy trên phone) |

**Cách chọn cửa sổ** (cố định, `scripts/ext75/sbs_render.py`):
- Gộp các lần bắt đầu cảnh báo của mọi hệ trong nhóm, theo từng đoạn.
- Lấy k cửa sổ 16 s có nhiều hệ cảnh báo nhất, không chồng nhau (k = 3 cho `ourspc_vs_oursphone` và `phone_vs_phone`, 2 cho hai nhóm còn lại).
- Thêm 1 cửa sổ yên tĩnh, không hệ nào cảnh báo, làm đối chứng.
- `index.csv` ghi cho mỗi file: đoạn, t0, độ dài cửa sổ, số hệ có cảnh báo trong cửa sổ.

**Lưu ý:**
- Cửa sổ được chọn theo số lần cảnh báo, chưa theo nhãn đúng/sai. Không dùng clip để kết luận hệ nào tốt hơn. Kết luận lấy từ bảng metric đã gán nhãn của amendment 75.
- Các lượt đo FPS trên phone không quay màn hình, để không làm lệch số đo.

**Tạo lại:**
- PC: `bash scripts/ext75/sbs_all.sh`
- Phone: `bash scripts/ext75/sbs_all.sh phone`

Chạy trong WSL, repo `E:/wt_app_test`, branch `app/exp-test-20261110`.
