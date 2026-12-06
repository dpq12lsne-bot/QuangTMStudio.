---
title: QuangTMStudio
emoji: 🎬
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# QuangTMStudio v17.6 — Bản Đóng Gói Triển Khai Web Công Khai (Cloud Deploy)

Gói mã nguồn này đã được tối ưu sẵn để chạy **không gặp lỗi** trên **Hugging Face Spaces (16GB RAM miễn phí)** hoặc **Render.com (Docker)**:
- Đã có sẵn **`Dockerfile`** tích hợp **FFmpeg + Font tiếng Việt** (không bị lỗi thiếu FFmpeg hay lỗi font phụ đề).
- Đã sửa `requirements.txt` (`audioop-lts; python_version >= "3.13"`) để cài mượt trên Docker Python 3.11.
- Đã cấu hình sẵn quyền ghi `UID 1000` (chống lỗi `Permission denied` trên Hugging Face Spaces) và cổng động `${PORT:-7860}` (tự khớp cả Hugging Face lẫn Render).
- Tích hợp sẵn endpoint `/health`, quyền chỉnh API Key chỉ dành cho Admin và model mặc định `gemini-3.5-flash-lite`.

## Biến môi trường nên cài trên Cloud (Settings -> Variables and secrets)
- `GEMINI_API_KEY`: Dán 1 hoặc nhiều Gemini API Key (cách nhau bằng dấu phẩy) để không mất key khi server khởi động lại.
- `GROQ_API_KEY`: (Tùy chọn) Dán Groq API Key nếu có.
- `QUANGTM_ADMIN_USER`: `dpq12lsne` (hoặc đổi theo ý muốn).
- `QUANGTM_ADMIN_PASS`: Đặt mật khẩu Admin mới cho bản công khai.
