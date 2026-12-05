# QuangTMStudio v17.7 — Kho Phim Nước Ngoài & Trung Quốc Trực Tiếp Trên Web + Chống Văng Tài Khoản

## Các nâng cấp hoàn chỉnh trong phiên bản v17.7
1. **17 nền tảng phim nước ngoài (tập trung mạnh Trung Quốc) hiển thị, xem & tải ngay trên web:**
   - Gồm: Tổng Hợp Trung Quốc, Tencent / WeTV, iQIYI, Youku, MangoTV, Bilibili CN, Đoản Kịch TQ (短剧 / Hồng Quả), Douyin (抖音), Kuaishou (快手), Donghua 3D (国漫), CCTV / Hoa Ngữ, Hàn Quốc (K-Drama), Nhật Bản (J-Drama), Âu Mỹ (Hollywood), Thái Lan & Châu Á, Dailymotion Quốc Tế, Vimeo Quốc Tế.
   - Bấm nền tảng nào hiện danh sách phim ngay trên web, có đủ 3 nút trực tiếp trên từng thẻ: **▶ Xem**, **⬇ Tải** (MP4 về máy), **🎙️ Thu** (đưa thẳng vào phòng thu thuyết minh).
   - Loại bỏ hoàn toàn phim AI, tự động làm mới liên tục và tự dự phòng sang Dailymotion Public API nếu nguồn chính bị giới hạn trên Cloud IP.
2. **Sửa triệt để lỗi sắp hoàn thành bị văng khỏi tài khoản (trên Render 512MB RAM):**
   - Tối ưu hóa bộ nhớ RAM ở bước xuất video (64%–95%): giới hạn luồng FFmpeg an toàn cho Cloud (`-threads 2`), ghi file WAV theo khối nhỏ, hòa âm in-place, giải phóng RAM (`gc.collect()`) trước khi xuất MP4/MP3 tuần tự — chống tràn RAM 512MB.
   - Sửa lỗi đổi salt ngẫu nhiên của Admin mặc định sau khi restart và nâng cấp token tự phục hồi ký HMAC (`qtm3.*`) + tự khôi phục phiên ngầm ở giao diện, không còn văng nick giữa chừng.
3. **Nâng cấp tải đa nền tảng & nút Upload file `cookies.txt` 1 chạm trong Cài Đặt Admin.**
