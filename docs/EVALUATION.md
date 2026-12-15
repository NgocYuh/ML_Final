## 6 · Đánh giá hiệu năng phân loại

### 6.1 · Ma trận nhầm lẫn và kết quả theo lớp

Tập kiểm tra gồm 1.640 người. Quy ước lớp dương là **đã từng kết hôn** $(+1)$, lớp âm là **chưa từng kết hôn** $(-1)$. Ngưỡng phân loại của hàm quyết định là 0. Hàng biểu thị nhãn thực tế, cột biểu thị nhãn dự đoán.

Trong bảng theo lớp, **Support** là số người thực tế thuộc lớp, **Predicted** là số người được mô hình xếp vào lớp và **Correct** là số trường hợp đúng. Mỗi hàng lần lượt coi lớp tương ứng là lớp đích.

---

### 6.2 · Ý nghĩa các chỉ số

| Chỉ số | Cách tính trên tập kiểm tra | Diễn giải |
|---|---|---|
| Accuracy | $(TP+TN)/N=1.351/1.640$ | Mô hình phân loại đúng **82,38%** số người và phân loại sai 289 người. |
| Precision | $TP/(TP+FP)=478/626$ | Trong 626 người được dự đoán đã từng kết hôn, **76,36%** có nhãn thực tế tương ứng. 148 người bị xếp nhầm vào lớp này. |
| Recall | $TP/(TP+FN)=478/619$ | Mô hình nhận diện **77,22%** trong 619 người thực sự đã từng kết hôn, bỏ sót 141 người. |
| F1 lớp dương | $2TP/(2TP+FP+FN)=956/1.245$ | Trung bình điều hòa của Precision và Recall đạt **76,79%**. |
| Macro F1 | $(F1_{-1}+F1_{+1})/2$ | Gán trọng số bằng nhau cho hai lớp, đạt **81,29%**. |
| Balanced Accuracy | $(Recall_{-1}+Recall_{+1})/2$ | Trung bình tỷ lệ nhận diện đúng của từng lớp đạt **81,36%**. |

**Sai số tập trung ở đâu?** Lớp chưa từng kết hôn có 148 lỗi trên 1.021 người (14,50%). Lớp đã từng kết hôn có 141 lỗi trên 619 người (22,78%). Dù số lỗi tuyệt đối gần nhau, tỷ lệ lỗi của lớp đã từng kết hôn cao hơn **8,28 điểm phần trăm**. Đây là lý do cần xem cả Recall từng lớp và Macro F1 bên cạnh Accuracy.

---

### 6.3 · Vai trò của tuổi và các biến bổ sung

Giữ nguyên tập kiểm tra, kernel và siêu tham số. Mỗi mô hình SVM được huấn luyện lại với tập biến tương ứng. Quy tắc dự đoán lớp phổ biến nhất trong tập huấn luyện là mốc tham chiếu. Khi không có dự đoán dương, quy ước Precision bằng 0.

---

Quy tắc chọn lớp đa số đạt Accuracy 62,26% nhưng bỏ sót toàn bộ lớp dương. Dùng đủ 16 biến nâng Accuracy lên 82,38% và nhận diện được 478 trường hợp dương.

So với mô hình chỉ dùng tuổi, thêm 15 biến làm số dương giả giảm từ 156 xuống 148, đồng thời số trường hợp bỏ sót tăng từ 137 lên 141. Tổng số dự đoán đúng tăng 4, tương ứng **0,24 điểm phần trăm Accuracy**. Precision tăng nhưng Recall giảm. Khi loại tuổi, Recall chỉ còn 48,63%. Kết quả cho thấy mô hình phụ thuộc nhiều vào tuổi. Mức tăng nhỏ quan sát được chưa đủ để kết luận các biến bổ sung cải thiện hiệu năng một cách ổn định.

---

### 6.4 · Đường ROC và diện tích dưới đường cong

ROC biểu diễn tỷ lệ dương thật $TP/(TP+FN)$ theo tỷ lệ dương giả $FP/(FP+TN)$ khi thay đổi ngưỡng quyết định. Tại ngưỡng 0, hai tỷ lệ lần lượt là 77,22% và 14,50%.

Diện tích dưới đường cong (ROC-AUC) đạt **0,8910**. Khi chọn ngẫu nhiên một người từ mỗi lớp, mô hình có khoảng 89,10% khả năng xếp người thuộc lớp dương cao hơn, tính nửa điểm cho trường hợp hòa. Accuracy 82,38% đo tỷ lệ phân loại đúng tại một ngưỡng cụ thể.
