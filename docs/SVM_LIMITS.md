### Ưu điểm và hạn chế của SVM Kernel

| Đặc điểm | Ưu điểm | Hạn chế trong thực nghiệm |
|---|---|---|
| Hàm nhân | Biểu diễn ranh giới phi tuyến qua ma trận tương đồng mà không cần liệt kê các biến tương tác. | Kết quả phụ thuộc vào thang đo, loại kernel, C, gamma và bậc đa thức. |
| Lề mềm | Tham số C cho phép cân bằng độ rộng lề và mức phạt các điểm vi phạm. | C quá lớn có thể khiến mô hình nhạy với nhiễu. C quá nhỏ có thể làm mô hình bỏ qua cấu trúc hữu ích. |
| Support vectors | Sau khi huấn luyện, chỉ 2.741 trong 6.558 điểm train tham gia tính dự đoán. | Cài đặt này lưu ma trận kernel đầy đủ. Riêng ma trận float64 cần khoảng 344 MB khi huấn luyện. |
| Điểm quyết định | Có thể thay đổi ngưỡng để phân tích đánh đổi giữa nhận diện đúng và báo nhầm. | Điểm quyết định chưa được hiệu chỉnh thành xác suất. Đầu vào cần được xử lý thiếu trước khi tính kernel. |
