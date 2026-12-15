# Hỏi đáp nhanh

1. **Dữ liệu raw ở đâu?** OpenPsychometrics công bố RWAS gồm data.csv và codebook.txt. Bản Drive có cùng SHA-256. Nguồn áp dụng đồng ý tham gia, nhóm tự xử lý mã sai và thiếu.
2. **Vì sao là Sociology?** Câu hỏi nghiên cứu về việc người trả lời đã từng kết hôn hay chưa trong xã hội học gia đình. Chỉ dùng phần khảo sát bổ sung của RWAS.
3. **Vì sao gộp lớp?** Cả người đã kết thúc hôn nhân và người đang kết hôn đều từng kết hôn. Mất thông tin về trạng thái hiện tại khi gộp.
4. **Tại sao dùng ±1?** Để biểu diễn cả hai ràng buộc lề bằng y f(x) ≥ 1 khi không có vi phạm.
5. **Điểm nằm trong lề có luôn sai?** Không. Khi 0 < y f(x) < 1 vẫn đúng lớp nhưng vi phạm lề.
6. **Support vector có luôn nằm trên lề?** Nếu 0 < alpha < C thì nằm trên lề theo KKT. Khi alpha = C điểm có thể ở trong lề hoặc sai lớp.
7. **Bias tính thế nào?** Với support vector tự do, b bằng nhãn trừ tổng kernel có trọng số. Mã lấy trung điểm hai cận KKT lúc hội tụ.
8. **Tại sao chuẩn hóa?** Tuổi có miền rộng hơn mã 1–2. Thang đo ảnh hưởng tích vô hướng và khoảng cách.
9. **SVM xử lý thiếu thế nào?** Nhóm điền trung vị trước khi tính kernel. Không có cơ chế xử lý NaN trực tiếp trong SVM này.
10. **ROC-AUC có cần xác suất?** Có thể dùng điểm quyết định liên tục để xếp hạng. Notebook ưu tiên ma trận lỗi và chỉ số tại ngưỡng 0.
11. **Vì sao không chọn mô hình có Accuracy cao nhất?** Nhóm ưu tiên Macro F1 trong CV để mỗi lớp góp ngang nhau, rồi mới xét Accuracy khi hòa.
12. **Trùng SVC có chứng minh code luôn đúng?** Chỉ là bằng chứng trên tập này, kèm kiểm tra nghiệm hai điểm, giới hạn alpha, tổng có dấu và hội tụ.
13. **Nhược điểm thuật toán?** Ma trận train cần bộ nhớ bậc hai. Với 6.558 mẫu, riêng ma trận float64 khoảng 344 MB. Huấn luyện nhạy với tham số và số chiều.
14. **Vì sao không kết luận nhân quả?** Đây là quan sát cắt ngang, mẫu tự nguyện, có thể có yếu tố gây nhiễu.
15. **Nếu mất mạng?** Dùng output đã lưu để báo cáo. Muốn chạy mới phải truy cập được Drive hoặc bản gốc có cùng hash.
