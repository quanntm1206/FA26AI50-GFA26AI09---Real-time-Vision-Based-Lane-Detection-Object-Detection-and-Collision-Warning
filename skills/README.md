# Skills

## drawing-3d-paper-figures

Vẽ hình kiểu 3D cho paper/báo cáo **hoàn toàn bằng code** (matplotlib, không AI sinh ảnh, không cần LaTeX):

- sơ đồ kiến trúc mạng dạng khối tensor 3D (ResNet, FPN, YOLO, CLRNet...),
- sơ đồ pipeline hệ thống isometric có icon thiết bị (điện thoại, GPU, server, xe, cảnh báo).

Xuất PDF/SVG vector + PNG 300 dpi đúng bề rộng CVPR/IEEE/NeurIPS/Word, kèm bộ kiểm tra tự động
(bề rộng, cỡ chữ, font Type 3, chồng nhãn, mũi tên đè chữ, mù màu). Hình mẫu: `gallery/`.

### Cài đặt (dùng ở mọi nơi)

1. Tải `dist/drawing-3d-paper-figures.zip`.
2. claude.ai → **Customize → Skills → + → Upload a skill** → chọn file zip.
   (Cần bật Code execution: Settings → Capabilities.)
3. Claude Code đăng nhập bằng cùng tài khoản sẽ tự đồng bộ skill. Nếu dùng Claude Code bằng API key,
   giải nén vào thư mục skill cá nhân (PowerShell):

```powershell
Expand-Archive drawing-3d-paper-figures.zip -DestinationPath "$env:USERPROFILE\.claude\skills" -Force
```

Yêu cầu trên máy: Python 3.9+ với `matplotlib numpy pillow`. Tuỳ chọn: MiKTeX/TeX Live để xuất TikZ.

### Dùng

Chỉ cần nói tự nhiên, ví dụ: *"vẽ sơ đồ kiến trúc ResNet-18 + FPN + CLRNet cho paper CVPR"* hoặc
*"vẽ pipeline isometric điện thoại → lane/object/depth → fusion → cảnh báo cho báo cáo Word"*.
Skill viết một file spec JSON, render, chạy kiểm tra, xem ảnh rồi sửa; bạn nhận PDF + PNG + SVG + spec.

### Phát triển

- Mã nguồn skill: `drawing-3d-paper-figures/`; eval: `evals/drawing-3d-paper-figures/evals.json`.
- Đóng gói lại sau khi sửa: `python skills/package_skill.py skills/drawing-3d-paper-figures`
  (kiểm tra frontmatter theo luật claude.ai, xoá `__pycache__`, zip với thư mục skill làm gốc).
