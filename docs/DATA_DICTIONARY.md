# Ứng dụng SVM Kernel để dự đoán người tham gia khảo sát đã từng kết hôn hay chưa

**Xã hội học gia đình · Nhóm 13 · HCMUTE**

**Mục tiêu.** Nghiên cứu đánh giá liệu thông tin về học vấn, môi trường sống, gia đình và tính cách có giúp nhận diện người từng kết hôn chính xác hơn khi đã biết tuổi hay không.

**Cách kiểm tra.** Mỗi người có 16 đặc trưng. Mô hình học từ những người đã trả lời câu hỏi về hôn nhân. Khi kiểm tra, nhóm giữ riêng câu trả lời thực tế để đối chiếu với dự đoán của SVM.

| Nhãn dự đoán | Ý nghĩa tại thời điểm khảo sát |
|---|---|
| −1 | Chưa từng kết hôn |
| +1 | Đang kết hôn hoặc từng kết hôn trước đây |

Đầu ra có hai nhóm nên đây là **bài toán phân loại nhị phân**. Dữ liệu chỉ phản ánh thời điểm khảo sát và không cho biết ai sẽ kết hôn trong tương lai.

## 1 · Nguồn khảo sát

[OpenPsychometrics](https://openpsychometrics.org/_rawdata/) công bố phản hồi RWAS thu thập trực tuyến năm 2015. Người tham gia tự nguyện đồng ý cho dùng dữ liệu. Nhóm sử dụng phần khảo sát bổ sung về xã hội và tính cách. Không dùng điểm thái độ chính trị, thông tin nhạy cảm không cần thiết hay thời gian làm bài. Mẫu tự chọn giới hạn khả năng suy rộng.

## 2 · Đọc nhãn và kiểm tra dữ liệu thô

Theo codebook, `married` bằng 1 nếu chưa từng kết hôn, 2 nếu đang kết hôn và 3 nếu trước đây từng kết hôn. Nhóm gộp 2 và 3 vì cả hai đều đã trải qua hôn nhân.

| Biến | Diễn giải và quy ước |
|---|---|
| age | Tuổi tự khai. Chọn 18–100 để nghiên cứu người trưởng thành và loại tuổi phi lý. |
| education, urban | Học vấn 1–4, khu vực lớn lên 1–3 từ nông thôn đến đô thị. |
| engnat, voted | Tiếng Anh là tiếng mẹ đẻ, đã bỏ phiếu trong năm qua. 1 có, 2 không. |
| familysize | Số con của mẹ người trả lời, tính cả họ. Nhóm quy ước khoảng 1–30. |
| TIPI1–10 | Mười phát biểu về tính cách, từ 1 đến 7. Dùng từng câu như một biến thứ bậc. |

Mã 0 ở những trường trên nằm ngoài miền hợp lệ. Các ngưỡng tuổi và quy mô gia đình do nhóm chọn. Dùng mã thứ bậc dạng số giả định khoảng cách giữa các mức bằng nhau.

## 3 · Thiết kế tập huấn luyện và tập kiểm tra

Tập huấn luyện gồm 6.558 quan sát và tập kiểm tra gồm 1.640 quan sát. Phép chia phân tầng duy trì tỷ lệ hai lớp. Trong từng lượt kiểm định chéo, nhóm tính trung vị trên phần huấn luyện để điền thiếu, sau đó ước lượng trung bình và độ lệch chuẩn để chuẩn hóa cả hai phần.

Tập kiểm tra được giữ ngoài quy trình chọn siêu tham số. Phần 7 trình bày giới hạn của thiết kế đánh giá.
