# QuangTMStudio v19.1 — Tích Hợp ElevenLabs API Key (`sk_...`) + Chống Treo RAM Render

## Tính năng mới trong bản v19.1
1. **Tích hợp đầy đủ ElevenLabs API Key (`https://elevenlabs.io/app/developers/api-keys`)**:
   - **ElevenLabs Scribe Cloud ASR (`scribe_v2` / `scribe_v1`)**: Bóc tách lời thoại tiếng Trung, Việt, Anh, Hàn, Nhật... trực tiếp trên đám mây ElevenLabs (0 tốn RAM trên Render, hết hẳn tình trạng treo ở mốc 22%).
   - **ElevenLabs Neural TTS (`eleven_flash_v2_5` / `eleven_multilingual_v2`)**: Bổ sung 6 giọng thuyết minh điện ảnh VIP (`George`, `Brian`, `Liam`, `Lily`, `Rachel`, `Charlotte`) + tự động chuyển về Edge TTS miễn phí nếu hết ký tự.
   - **Kiểm tra số ký tự còn lại ngay trên web**: Bấm **🧪 Kiểm Tra API Key** trong mục **Cài Đặt API Key** để xem trực tiếp gói cước và số ký tự ElevenLabs còn lại.
   - Hỗ trợ biến môi trường `ELEVENLABS_API_KEY` trên Render Dashboard.
2. **Bảo vệ chống tràn RAM 512MB trên Render Free Tier**:
   - Tự động chặn nạp `faster-whisper` cục bộ khi phát hiện môi trường Render 512MB RAM để không bao giờ bị treo tiến trình ở 22%.
