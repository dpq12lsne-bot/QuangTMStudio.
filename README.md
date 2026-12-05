# QuangTMStudio v19.5 PRO MAX — Ultra-Fast Processing & Zero-Overlap Lip-Sync Engine

## Các lỗi đã kiểm tra, sửa triệt để & tối ưu trong v19.5 PRO MAX
1. **Chống đè tiếng & Bắt nhịp chuẩn xác từng câu thoại (Zero-Overlap + Adaptive Drift Catch-Up):**
   - Sửa lỗi chồng giọng (`overlap`) khi câu thuyết minh trước kéo dài hơn mốc bắt đầu câu sau: hệ thống luôn giữ khoảng nghỉ tối thiểu `40ms` giữa 2 câu và tự động điều tiết tốc độ câu tiếp theo để bắt kịp ngay lại khung hình gốc mà không bị trễ dây chuyền.
   - Kết hợp `base_speed` cảm xúc từng câu vào điều tốc Neural TTS bản địa ngay từ bước tổng hợp giọng, giảm số lần gọi FFmpeg xử lý lại và giữ giọng đọc tự nhiên, tròn vành rõ chữ (giới hạn ngưỡng tối đa `1.46x`, không bao giờ bị biến dạng giọng).
   - Tinh chỉnh định mức độ dài câu dịch Tiếng Việt (`~2.95 từ/giây`) để câu thoại vừa đủ ý, mượt mà, khớp đúng thời lượng từng cảnh phim.
2. **Tăng tốc xử lý video tối đa:**
   - Tăng luồng nhận diện giọng nói Groq Whisper lên `6 luồng song song`, kết hợp `24 luồng TTS song song`, hòa âm NumPy Vector `< 0.1s` và xuất `Stream Copy 2 giây`.
3. **Sửa lỗi đồng bộ hàng đợi & khôi phục phiên chạy ngầm:**
   - Sửa lỗi không tự nối lại thanh tiến độ khi tải lại trang lúc video đang ở trạng thái chờ hàng đợi (`queued`), đồng bộ tham số `auto_highlight` cho chế độ hàng đợi nhiều video và đồng bộ thanh giám sát khi bấm Xuất lại video (`rerender`).
