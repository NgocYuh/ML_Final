# Đồ án cuối kỳ Học máy · Ứng dụng SVM Kernel để dự đoán người tham gia khảo sát đã từng kết hôn hay chưa

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NgocYuh/ML_Final/blob/main/SVM_Kernel_Final.ipynb)

Nhóm 13 nghiên cứu khả năng dự đoán người trả lời đã từng kết hôn hay chưa từ 16 biến nhân khẩu học, xã hội và tính cách trong khảo sát [RWAS](https://openpsychometrics.org/_rawdata/). Xem [từ điển dữ liệu](docs/DATA_DICTIONARY.md), [mã giả và phép tính tay](docs/PSEUDOCODE.md), [kịch bản 10 phút](docs/BAO_CAO.md) và [hỏi đáp](docs/Q_AND_A.md).

## Minh họa ba kernel

![Đường biên Linear, Polynomial và RBF trên cùng 100 điểm mô phỏng](results/figures/boundaries.png)

Đường đậm biểu thị ranh giới giữa hai lớp. Các điểm hai chiều chỉ dùng để minh họa hình học. Kết quả của nghiên cứu được tính trên 16 đặc trưng RWAS. Xem [phép tính tay](docs/KERNELS.md) và [ưu điểm, hạn chế](docs/SVM_LIMITS.md).

## Chạy thử

**Google Colab** · Nhấn **Open in Colab** ở đầu trang, sau đó chọn **Runtime → Run all**. Notebook tự tải dữ liệu từ Google Drive và kiểm tra SHA-256. Nếu tải từ Drive thất bại, notebook thử nguồn OpenPsychometrics. Cần kết nối mạng khi chạy lại.

Nếu Colab yêu cầu quyền truy cập GitHub, thành viên nhóm có thể tải [notebook độc lập](SVM_Kernel_Final.ipynb) và mở bằng Colab. Khi nộp bài, chỉ cần gửi bản notebook đã lưu kết quả và duy trì quyền đọc dữ liệu Drive.

**PowerShell** · Từ thư mục gốc của repo, chạy lần lượt

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python run.py

Nếu cần chạy ngoại tuyến, đặt biến RWAS_ZIP trỏ đến ZIP gốc trước khi chạy run.py. Kết quả ghi vào results/tables và results/figures. CSV dùng tỷ lệ 0–1. Notebook hiển thị bảng test theo phần trăm.

## Đọc mã theo thứ tự

| Tệp trong src | Vai trò |
|---|---|
| boundaries.py | Kiểm chứng phép tính tay và mô phỏng đường biên ba kernel |
| export_data.py | Lưu tập train, test và tham số chuẩn hóa |
| data_loader.py | Đọc ZIP từ Drive, kiểm tra hash và giải mã phản hồi cùng codebook |
| preprocessing.py | Kiểm tra miền, gộp nhãn, chia phân tầng, tạo fold, điền thiếu và chuẩn hóa |
| kernels.py | Ma trận Linear, Polynomial và RBF |
| svm_smo.py | Chọn cặp biến, tính bước khả thi, cập nhật, kiểm tra KKT, bias, dự đoán |
| metrics.py | Đếm lỗi, Precision, Recall, F1, Balanced Accuracy và tích phân ROC |
| experiments.py | Duyệt 21 cấu hình, chạy 5 fold, huấn luyện lại và kiểm tra ảnh hưởng của tuổi |
| visualization.py | Biểu đồ khám phá, ví dụ hai điểm, CV, ma trận và ROC |
| validation.py | Đối chiếu sau dự đoán với scikit-learn |

NumPy thực hiện toán ma trận và thống kê cơ bản. Pandas đọc và tổ chức bảng. Matplotlib vẽ biểu đồ. Phần học SVM, chia tập, tìm tham số và đánh giá chính do nhóm tự cài đặt. Chỉ validation.py dùng sklearn.

## Kết quả tái lập

Phép chia phân tầng với hạt giống ngẫu nhiên 42 dành 80% quan sát cho huấn luyện. Nhóm đánh giá 21 cấu hình bằng kiểm định chéo 5 phần trên 650 quan sát của tập huấn luyện. Cấu hình có Macro F1 trung bình cao nhất được huấn luyện lại trên toàn bộ 6.558 quan sát.

| Mô hình | Accuracy | Precision | Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Polynomial bậc 3, C = 4, gamma = 1/64 | 82,38% | 76,36% | 77,22% | 81,29% |
| Chỉ tuổi | 82,13% | 75,55% | 77,87% | 81,10% |
| Bỏ tuổi | 72,32% | 68,88% | 48,63% | 68,30% |

Mô hình dùng 6.558 mẫu train và 1.640 mẫu test. Đọc [giới hạn](docs/CONCLUSION.md) trước khi trình bày.

## Đánh giá trên tập kiểm tra

| Lớp | Số mẫu | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Chưa từng kết hôn | 1.021 | 86,09% | 85,50% | 85,80% |
| Đã từng kết hôn | 619 | 76,36% | 77,22% | 76,79% |

Chênh lệch Recall giữa hai lớp là 8,28 điểm phần trăm. Mô hình đạt Balanced Accuracy 81,36% và ROC-AUC 0,8910. Xem [phân tích các chỉ số](docs/EVALUATION.md), [kết quả theo lớp](results/tables/per_class.csv) và [ma trận nhầm lẫn](results/tables/confusion.csv).

## Cập nhật notebook

Chỉnh mã trong src và nội dung trong docs trước. Chạy python build_notebook.py để tạo lại notebook. Bước này thay thế notebook và xóa output cũ. Chạy lại toàn bộ và lưu trước khi nộp. Khi thay đổi cấu hình, cập nhật số liệu trong README và docs sau khi kiểm tra.


## Dữ liệu đã xử lý

Dữ liệu gốc và dữ liệu đã xử lý được lưu trên Drive, tách khỏi mã nguồn. Chạy run.py hoặc mục 3.1 của notebook để tạo results/processed/RWAS_processed.zip. Tệp gồm cleaned.csv (đã điền thiếu, chưa chuẩn hóa), train_scaled.csv, test_scaled.csv và preprocessing.csv. Cột married_binary chứa nhãn, split ghi tập dữ liệu. Loại cả hai khỏi đầu vào. Mỗi lần kiểm định chéo vẫn sử dụng nguồn raw và tính lại tham số theo từng fold để tránh rò rỉ. Trên Colab, cần lưu ZIP vào Drive nếu muốn giữ sau khi phiên kết thúc.
