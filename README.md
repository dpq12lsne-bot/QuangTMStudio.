# QuangTMStudio v17.6 — Bản Triển Khai Đa Nền Tảng Chống Chặn & Cập Nhật Phim Liên Tục

## Những nâng cấp chính trong gói này
1. **Đã gỡ hoàn toàn mục phim AI & poster AI**, thay bằng mục **Cập Nhật Phim Mới** cho phim bình thường (`Phim lẻ`, `Phim bộ`, `Phim ngắn`, `Tóm tắt phim`, `Tài liệu`) tự động xoay vòng làm mới liên tục.
2. **Sửa lỗi không truy cập được các nền tảng khác:** Mở trực tiếp YouTube, TikTok, Douyin, Bilibili, Facebook Watch, Dailymotion, Vimeo, X/Twitter sang tab mới bằng IP cá nhân của người dùng (không bị lỗi chặn nhúng iframe) kèm nút **↗ Mở trang gốc** trong trình xem.
3. **Sửa lỗi tải video đa nền tảng (`/api/fetch-url`):**
   - Tích hợp `yt-dlp` bản mới nhất trong `Dockerfile`.
   - Cơ chế thử lại nhiều client giả lập (`android/web`, `ios/mweb`, `tv_embedded`) và nhiều định dạng dự phòng, tự động chuyển đổi sang MP4 chuẩn qua FFmpeg.
   - Hỗ trợ **`YT_DLP_COOKIES`** (Netscape `cookies.txt` hoặc Base64) và **`OUTBOUND_PROXY_URL`** qua biến môi trường Render hoặc dán trực tiếp trong mục **Cài Đặt API Key** của Admin.
4. **Chống văng đăng nhập khi Render khởi động lại:** Phiên đăng nhập sử dụng token ký HMAC (`qtm2.*`) giữ trạng thái đăng nhập bền vững khi container khởi động lại, nhưng vẫn tự động hủy ngay khi đổi mật khẩu hoặc bị Admin khóa.

## Biến môi trường trên Render (Environment Variables)
- `QUANGTM_ADMIN_USER`: `dpq12lsne`
- `QUANGTM_ADMIN_PASS`: Đặt mật khẩu Admin mới
- `GEMINI_API_KEY`: Dán 1 hoặc nhiều Gemini API Key (cách nhau bằng dấu phẩy)
- `GROQ_API_KEY`: *(Tùy chọn)* Groq API Key
- `YT_DLP_COOKIES`: *(Tùy chọn)* Nội dung `cookies.txt` (hoặc Base64) để tải video giới hạn đăng nhập trên YouTube/TikTok/Bilibili/Facebook
- `OUTBOUND_PROXY_URL`: *(Tùy chọn)* Proxy nếu cần vượt chặn IP vùng
