# QuangTMStudio v19.3 — Bản Rà Soát Toàn Diện (ElevenLabs AI + Chống Văng Tài Khoản + Sạch Lỗi Giao Diện)

## Các lỗi vừa phát hiện và sửa triệt để trong v19.3
1. **Sửa lỗi lặp thẻ HTML ở nhãn `1. ElevenLabs API Key` (`index.html`)** và dọn sạch thông báo kiểm tra key còn sót chữ Gemini.
2. **Mở khóa ElevenLabs Scribe cho công cụ Speech-to-Text độc lập (`/api/stt-standalone`)** và gỡ bỏ nhánh gọi Gemini cũ trong endpoint này.
3. **Sửa chức năng viết lại từng câu thoại (`/api/retranslate-line`)** hoạt động trơn tru ngay cả khi chỉ dùng ElevenLabs API Key (tự động dùng Neural Fallback thay vì báo lỗi thiếu API Key).
4. **Giữ nguyên toàn bộ nâng cấp từ v19.2**: Signed Session Token chống văng tài khoản khi xuất video trên Render, HTTP Keep-Alive Pool cho ElevenLabs TTS và co giãn tốc độ `atempo` mượt lên tới `1.85x–2.05x`.
