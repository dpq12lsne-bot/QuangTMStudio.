# QuangTMStudio v19.1 PRO — Rà Soát Toàn Diện, Vá 7 Lỗi Ẩn & Giữ Nguyên 100% Tính Năng

## 1. 7 lỗi đã rà soát & sửa dứt điểm trong v19.1 PRO
1. **Lỗi giao diện Light Mode khi di chuột (hover):** Ở chế độ Sáng, di chuột vào thanh bên trái, thanh pill trên cùng hoặc nút phụ khiến chữ chuyển trắng bị chìm hoặc nền nháy tối. Đã chuẩn hóa toàn bộ trạng thái `:hover` và màu viền thông báo (Xanh/Đỏ) cho chế độ Sáng.
2. **Lỗi đổi mật khẩu trong Hồ sơ bị văng đăng nhập (401):** Khi người dùng đổi mật khẩu, máy chủ trước đây không cấp lại token phiên mới khiến thao tác tiếp theo bị báo `401`. Đã tự động cấp lại token phiên mới và cập nhật luôn thông tin ghi nhớ đăng nhập.
3. **Lỗi hộp thoại Đăng nhập / Đăng ký không đổi màu tab & thông báo duyệt tĩnh:** Đã đồng bộ trạng thái tab đang chọn và tự kiểm tra `/api/auth/registration-policy` để hiển thị đúng trạng thái duyệt tài khoản theo cấu hình Admin.
4. **Lỗi Xuất Lại Video (`/api/rerender`) gặp 404 sau khi khởi động lại & chạy ngoài hàng đợi RAM:** Đã tự phục hồi dự án từ bản lưu đĩa và đưa tác vụ xuất lại vào chung hàng đợi tuần tự chống tràn RAM 512MB.
5. **Lỗi kẹt `currentFetchedId` sau khi chạy xong video đơn & thiếu cập nhật nhãn nút khi rớt mạng:** Đã xóa `currentFetchedId` ngay khi nộp tác vụ đơn và khôi phục nhãn nút `#startBtn` ở mọi nhánh kết thúc.
6. **Lỗi nút chọn tốc độ đọc (`1.02x / 1.15x / 1.26x / 1.35x`) & nút chuyển âm thanh Song Song không đổi màu nút đang bật:** Đã đồng bộ trạng thái sáng chính xác theo lựa chọn thực tế.
7. **An toàn luồng đọc JSON Body trong middleware xác thực:** Tự động nạp lại luồng `_receive` sau khi đọc `request.body()` để các API JSON không bao giờ bị treo nếu gửi token trong thân JSON.

## 2. Giữ nguyên 100% tính năng & giao diện PRO
- Giao diện **QuangTMStudio PRO** vũ trụ kiếm hiệp + nút chuyển đổi nhanh **Sáng / Tối (`☀️ Sáng` / `🌙 Tối`)** lưu không nháy màn hình.
- Đầy đủ: Hàng đợi đa video tuần tự chống tràn RAM, chạy ngầm có thông báo, tải 4K/2K chuẩn **H.264 MP4 + AAC** cho iPhone/CapCut, đóng gói **ZIP** hàng loạt, xóa hàng loạt giải phóng dung lượng, tìm kiếm & lọc nhanh kho dự án, kho 16 trang phim chặn clip AI và bảng Quản trị Admin.
