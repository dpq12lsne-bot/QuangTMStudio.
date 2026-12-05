# QuangTMStudio v18.0 PRO — Thuyết Minh Tiếng Việt Khớp Nhịp & Kho Phim 16 Trang

## Nâng cấp chính trong bản v18.0 PRO
1. **Kho 16 trang phim riêng biệt trên 17 nền tảng nước ngoài & Trung Quốc:**
   - Mỗi trang (Trang 1 → Trang 16) dùng chủ đề tìm kiếm riêng kết hợp loại trừ URL trùng lặp (`exclude_urls`) và bộ đệm nhanh 5 phút, hiển thị các clip khác nhau giữa các trang ngay trong web (xem trực tiếp, tải MP4, hoặc đẩy thẳng vào phòng thu).
   - Bộ lọc chặn clip/phim AI kép trên cả tiêu đề, tên kênh và từ khóa tìm kiếm.
2. **Thuyết minh 100% Tiếng Việt & bắt kịp nhịp độ lời thoại video:**
   - Khống chế số từ tiếng Việt vừa khít theo từng giây thoại gốc, tự động phát hiện & dịch bù cả câu tiếng Anh/Trung/Hàn/Nhật bị sót.
   - Bộ đồng bộ nhịp độ (`Zero-Drift Lip-Sync`) tự co giãn mượt `atempo` (lên tới `1.98x` không méo tiếng) và giới hạn độ lệch mốc tối đa `0.08s`, kèm 3 nút chọn nhanh tốc độ (`1.02x`, `1.15x`, `1.26x`).
3. **Sửa triệt để các lỗi & tăng tốc xử lý trên Render 512MB RAM:**
   - Sửa lỗi hỏng API Key khi nhập nhiều Gemini/Groq Key phân tách dấu phẩy ở bước nhận diện giọng nói (ASR).
   - Sửa lỗi crash khi video tải lên không có track âm thanh gốc.
   - Tối ưu RAM khi hòa âm & xuất video (chống tràn 512MB RAM), token HMAC tự phục hồi (`qtm3.*`) không bị văng nick khi sắp hoàn thành.
4. **Giao diện Studio hiện đại:** Glassmorphism tối giản, hệ thống thông báo Toast mượt mà, kéo thả tệp, quản lý dự án & Upload `cookies.txt` 1 chạm.
