# QuangTMStudio v19.0 — Bản Chuẩn Chạy Cả Render Cloud & Windows Local (100% Không Cần API Key)

## Sửa lỗi Deploy Render (`Exited with status 1`)
- **Nguyên nhân:** Thư viện `audioop-lts` chỉ dành cho Python 3.13+ trên Windows, còn máy chủ Render chạy Python 3.11/3.12 (đã có sẵn `audioop`) nên `pip install` báo lỗi `No matching distribution found for audioop-lts`.
- **Cách khắc phục:** Cập nhật `requirements.txt` với điều kiện phiên bản chuẩn PEP 508:
  `audioop-lts; python_version >= "3.13"`
  Giúp cài đặt thành công 100% trên cả **Render (Linux Python 3.11/3.12)** lẫn **Windows 10 (Python 3.13/3.14)**.

## Triển khai lên GitHub & Render
1. Giải nén **`QuangTMStudio-v19.0-RenderAndWindows-Pro.zip`** và tải toàn bộ tệp (`app.py`, `index.html`, `requirements.txt`, `Dockerfile`) lên repository GitHub của bạn.
2. Trên Render, bấm **Manual Deploy → Deploy latest commit**.
