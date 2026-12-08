# QuangTMStudio v19.6 — Thuyết Minh Tiếng Trung → Tiếng Việt Siêu Tốc & Bắt Kịp 100% Lời Thoại

## Nâng cấp chính trong bản v19.6
1. **Nhận diện giọng nói tiếng Trung (`zh`) & Dịch 100% sang tiếng Việt không sót chữ nào**:
   - Tự động nhận diện lời thoại tiếng Trung qua **ElevenLabs Scribe** hoặc **Groq Whisper Large v3**.
   - Bổ sung lớp rà soát cuối cùng: nếu bất kỳ câu nào còn sót chữ Hán (CJK) hoặc chưa dịch, hệ thống tự động dịch bù ngay lập tức bằng Neural Translate + Từ điển tên nhân vật.
2. **Tăng tốc độ xử lý & Bắt kịp nhịp thoại nhanh của phim Trung**:
   - Chia đoạn nhận diện gọn (`<= 3.2s`–`3.8s`) và mở khóa bộ co giãn nhịp `atempo` mượt lên tới `2.25x` để giọng thuyết minh tiếng Việt bám sát từng nhịp cắt cảnh mà không nuốt chữ.
