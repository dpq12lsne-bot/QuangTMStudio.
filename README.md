# QuangTMStudio v19.7 PRO MAX — UltraBypass Multi-Layer Downloader (Đủ 8 Tệp)

## Các lỗi nghiêm trọng đã khắc phục triệt để trong v19.7
1. **Gỡ bỏ hoàn toàn cookie giả trên YouTube:** Bản cũ tự bơm cookie giả (`VISITOR_INFO1_LIVE`) khiến `yt-dlp` tắt client iOS/Android và YouTube chặn bot ngay lập tức trên Render. Bản v19.7 chỉ dùng cookie YouTube khi bạn nạp cookie đăng nhập thật (`SID` / `LOGIN_INFO` / `SAPISID`), đồng thời báo rõ tình trạng cookie thật/giả trong trang Cài Đặt.
2. **Động cơ tải 4 lớp chống treo 4% trên Render:**
   - **Lớp 1:** `yt-dlp` kèm Cookie YouTube thật (nếu đã nạp) qua profile `tv/mweb/web`.
   - **Lớp 2:** `yt-dlp` không cookie qua luồng di động & nhúng (`ios`, `android_vr`, `tv_embedded`, `web_embedded`).
   - **Lớp 3:** Tự động chuyển luồng qua các cổng trung gian công khai (**Invidious API** & **Piped Stream API**) khi IP datacenter Render bị YouTube chặn bot, cập nhật số `MB` và `%` trực tiếp khi tải.
   - **Lớp 4:** Nếu video vẫn bị khóa vùng/bản quyền nặng, hiển thị ngay nút **Chép Link & Mở Cobalt** + **Chọn File Vừa Tải** thay vì đứng treo vô hạn ở 4%.
3. **Sửa lỗi JS trong `<head>` của `index.html`:** Khôi phục hoạt động hoàn chỉnh cho các nút Tạo Caption SEO, Cắt Highlight 40s, Hậu Kỳ Reup 9:16 và Quản Lý Dung Lượng/Sao Lưu Admin.
4. **Nâng cấp `Dockerfile` & `requirements.txt`:** Bổ sung `nodejs`, `curl`, `yt-dlp[default]` và `curl-cffi` để giải thử thách JS/TLS mới của YouTube trên Render.

## Đủ 8 tệp trong gói
`app.py`, `index.html`, `requirements.txt`, `render.yaml`, `Dockerfile`, `.dockerignore`, `.gitignore`, `README.md`.
