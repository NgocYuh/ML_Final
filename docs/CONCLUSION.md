## 7 · Kết luận và giới hạn nghiên cứu

Trong 21 cấu hình khảo sát, SVM với kernel đa thức bậc 3 đạt Macro F1 trung bình cao nhất khi kiểm định chéo. Trên 1.640 quan sát kiểm tra, mô hình đạt Accuracy 82,38% và Macro F1 81,29%. Tỷ lệ nhận diện người từng kết hôn thấp hơn tỷ lệ nhận diện người chưa từng kết hôn.

**Câu hỏi nghiên cứu.** Với cùng cấu hình SVM, bổ sung 15 biến ngoài tuổi giúp phân loại đúng thêm 4 người nhưng bỏ sót thêm 4 trường hợp thuộc lớp dương. Kết quả chưa cho thấy lợi ích nhất quán của việc bổ sung các biến này.

**Giới hạn.** Dữ liệu cắt ngang thu thập từ người tự nguyện tham gia khảo sát trực tuyến. Các mối liên hệ quan sát được không đủ để suy luận nhân quả hoặc dự báo hôn nhân tương lai. Mẫu 650 người dùng để chọn siêu tham số có thể làm thứ hạng các kernel dao động. Việc đã xem kết quả trên tập kiểm tra trong giai đoạn thăm dò có thể làm ước lượng hiệu năng lạc quan. Cần đánh giá trên một mẫu độc lập để xác định khả năng khái quát.
