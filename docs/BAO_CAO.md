# Bảo vệ SVM Kernel • 10 phút trình bày, 5 phút hỏi đáp

Mở SVM_Kernel_Final.ipynb trên Colab, chạy tất cả trước giờ báo cáo và giữ output. Khi trình bày, dùng mục lục bên trái để nhảy tới tiêu đề. Không đợi huấn luyện lại trên lớp. Không cần ZIP bên cạnh notebook. Giữ quyền đọc cho tệp Drive đã liên kết.

## Người thứ nhất · 0–5 phút

**0:00–0:40 • Câu hỏi đầu notebook**

“Nhóm em dùng SVM Kernel để dự đoán người trả lời khảo sát đã từng kết hôn hay chưa. Mỗi người được xếp vào một trong hai nhóm nên đây là bài toán phân loại nhị phân. Nhóm em giữ riêng câu trả lời thực tế để chấm dự đoán. Câu hỏi chính là khi đã biết tuổi, thêm 15 biến có giúp mô hình dự đoán chính xác hơn không?”

Chỉ vào câu hỏi married. Đang kết hôn và trước đây đã kết hôn cùng thuộc lớp dương. Đây là trạng thái tự khai tại thời điểm khảo sát năm 2015.

**0:40–1:45 • Mục 2 và 3**

Chỉ vào biểu đồ. “Từ 9.881 phản hồi, nhóm loại 39 nhãn không hợp lệ, tiếp tục loại 1.644 dòng ngoài độ tuổi nghiên cứu. Có người nhập tuổi tới 8.008. Còn 8.198 mẫu, khoảng 62% chưa từng và 38% đã từng kết hôn. Nếu luôn đoán nhóm đông hơn thì đã đúng khoảng 62%.”

Nêu 787 ô đặc trưng cần điền. Giải thích điền trung vị và chuẩn hóa theo phần train của từng fold. Chuyển sang thuật toán, bỏ qua bảng mã chi tiết.

**1:45–2:45 • Mục 4, công thức**

“SVM tìm biên tách lớp với lề rộng. C càng lớn, mô hình phạt vi phạm lề càng nặng. Linear dùng tích vô hướng. Polynomial cho phép tương tác giữa các biến. RBF đo độ tương tự theo khoảng cách. Gamma lớn khiến ảnh hưởng của một điểm giảm nhanh theo khoảng cách.”

**2:45–3:40 • Mã giả**

“Ta khởi tạo alpha bằng 0. Tổng alpha nhân nhãn phải luôn bằng 0. Thay đổi riêng một hệ số sẽ phá ràng buộc, vì vậy mỗi lượt SMO chuyển cùng một lượng giữa hai hệ số có dấu. Nhóm chọn cặp có thể cải thiện mục tiêu, giới hạn bước để alpha ở trong khoảng từ 0 đến C. Dừng khi sai số KKT dưới ngưỡng.”

**3:40–5:00 • Chạy tay và hình hai điểm**

Chỉ lần lượt vào 2, 4, 10 trong ma trận. Tính độ cong 10 + 2 − 8 = 4, chênh lệch bằng 2, bước bằng 0,5. Hai alpha đều là 0,5. Từ đó w = (1,0), b = −2. Chỉ hai đường đứt, đường giữa và ngôi sao. Điểm mới có tọa độ ngang 4 nên điểm quyết định bằng 2, thuộc lớp dương. Nhấn mạnh đây là ví dụ Linear dễ tính tay.

## Người thứ hai · 5–10 phút

**5:00–6:00 • Mục 4, ba kernel và đường biên**

Trong 35 giây đầu, chỉ vào bảng và hình. “Với hai điểm vừa tính, tích vô hướng và bình phương khoảng cách đều bằng 4. Chọn gamma bằng 0,5 và bậc 2, Linear cho 4, Polynomial cho 9, RBF cho khoảng 0,1353. Ở hình mô phỏng, Linear chỉ kẻ được đường thẳng, hai kernel còn lại tạo được đường cong. Đổi lại, nhóm phải điều chỉnh siêu tham số và lưu ma trận kernel.”

Chỉ vào kernel_matrix, hai dòng cập nhật alpha và decision_function. “Nhóm dùng NumPy để tính ma trận kernel và tối ưu SMO. Sau khi huấn luyện, chỉ cần các điểm có alpha dương để dự đoán. Trên dữ liệu thật có 2.741 support vectors trong 6.558 mẫu train.” Không đọc từng hàm.

**6:00–7:10 • Mục 5, bảng chọn mô hình**

“Nhóm tự lập trình vòng tìm tham số, dùng 650 mẫu phân tầng từ train để so sánh 21 cấu hình trên 5 fold. Cả 105 lần huấn luyện đều dùng SMO tự viết. Macro F1 trung bình của Polynomial là 0,7853, RBF 0,7774 và Linear 0,7726. Chênh lệch nhỏ so với độ dao động giữa các fold.”

Chỉ cấu hình Polynomial bậc 3, C = 4, gamma = 1/64. Nhóm huấn luyện lại bằng SMO trên toàn bộ train và kiểm tra SVC cùng tham số. Hai mô hình cùng nhãn ở 1.640 mẫu test.

**7:10–8:40 • Mục 6, ma trận**

Chỉ hàng là thực tế, cột là dự đoán. “Mô hình phân loại đúng 873 người chưa từng và 478 người đã từng kết hôn. Accuracy bằng 1.351 chia 1.640, tức 82,38%. Nhìn cột bên phải, trong 626 người mô hình đoán đã từng kết hôn, 478 người thực sự như vậy. Precision là 76,36%. Nhìn hàng dưới, trong 619 người thực sự từng kết hôn, mô hình nhận ra 478 người. Recall là 77,22%. Có 148 dương giả và 141 trường hợp bỏ sót. Recall của lớp chưa từng kết hôn đạt 85,50%, cao hơn 8,28 điểm phần trăm. Macro F1 đạt 81,29% vì mỗi lớp có trọng số bằng nhau.”

**8:40–9:35 • Biểu đồ bỏ tuổi**

“Khi bổ sung 15 biến ngoài tuổi, số dương giả giảm từ 156 xuống 148 nhưng số người từng kết hôn bị bỏ sót tăng từ 137 lên 141. Mô hình chỉ đúng thêm 4 trường hợp. Khi bỏ tuổi, Recall giảm còn 48,63%. Như vậy tuổi mang phần lớn thông tin phân loại trong mẫu này.”

**9:35–10:00 • Kết luận**

“Nhóm đã kiểm chứng việc cài đặt SMO bằng cách đối chiếu dự đoán với SVC. Mẫu khảo sát tự nguyện và việc sử dụng tập kiểm tra trong giai đoạn thăm dò giới hạn khả năng khái quát. Nghiên cứu tiếp theo cần kiểm định trên một mẫu độc lập.”
