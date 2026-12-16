# Ứng dụng SVM Kernel để dự đoán người tham gia khảo sát đã từng kết hôn hay chưa

**Đồ án cuối kỳ môn Học máy · Nhóm 13**


[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NgocYuh/ML_Final/blob/main/SVM_Kernel_Final.ipynb) · [Notebook thực nghiệm](SVM_Kernel_Final.ipynb) · [Kết quả đánh giá](docs/EVALUATION.md)

## Tóm tắt

Khi đã biết tuổi của người tham gia khảo sát, các đặc điểm xã hội, gia đình và tính cách giúp nhận diện người từng kết hôn chính xác hơn đến mức nào?

Để trả lời câu hỏi này, nhóm xây dựng mô hình máy vectơ hỗ trợ (SVM) với ba hàm nhân Linear, Polynomial và RBF trên 8.198 phản hồi khảo sát RWAS. Nhóm tự cài đặt thuật toán tối ưu SMO bằng NumPy và đánh giá đóng góp của tuổi bằng cách thay đổi tập đặc trưng đầu vào.

Trên 1.640 quan sát kiểm tra, SVM với hàm nhân đa thức bậc 3 đạt **Accuracy 82,38% và Macro F1 81,29%**. So với mô hình chỉ sử dụng tuổi, mô hình đầy đủ phân loại đúng thêm 4 người nhưng bỏ sót thêm 4 người từng kết hôn. Kết quả cho thấy lợi ích của 15 biến bổ sung phụ thuộc vào loại sai số cần hạn chế.

## 1. Dữ liệu và biến mục tiêu

Nghiên cứu sử dụng phần khảo sát bổ sung của *Right-Wing Authoritarianism Scale* (RWAS), do [OpenPsychometrics](https://openpsychometrics.org/_rawdata/) thu thập trực tuyến năm 2015. Đơn vị phân tích là một người trả lời khảo sát. Biến mục tiêu `married` phản ánh tình trạng hôn nhân tự khai tại thời điểm trả lời.

| Nhãn | Câu trả lời trong khảo sát | Số người | Tỷ lệ |
|---|---|---:|---:|
| −1 · Chưa từng kết hôn | Chưa từng kết hôn | 5.106 | 62,28% |
| +1 · Đã từng kết hôn | Đang kết hôn hoặc đã kết thúc hôn nhân | 3.092 | 37,72% |

Trong 9.881 phản hồi ban đầu, nhóm loại 39 trường hợp có mã hôn nhân không hợp lệ và 1.644 trường hợp còn lại có tuổi ngoài khoảng 18–100. Nhóm sử dụng 16 đặc trưng gồm tuổi, học vấn, khu vực sinh sống thời thơ ấu, tiếng mẹ đẻ, quy mô gia đình, việc tham gia bầu cử và 10 mục tự đánh giá tính cách TIPI. [Từ điển dữ liệu](docs/DATA_DICTIONARY.md) mô tả cách mã hóa và miền giá trị của từng biến.

## 2. Phương pháp nghiên cứu

### 2.1. Mô hình SVM và thuật toán SMO

SVM tìm siêu phẳng phân tách hai lớp trong không gian đặc trưng. Tham số $C$ điều chỉnh mức phạt đối với các điểm vi phạm lề. Với hàm nhân $K$, điểm quyết định của một quan sát $x$ được tính theo công thức

$$
f(x)=\sum_{i\in SV}\alpha_i y_i K(x_i,x)+b.
$$

Mô hình gán nhãn $+1$ khi $f(x)\geq 0$ và nhãn $-1$ khi $f(x)<0$. Tập $SV$ gồm các vectơ hỗ trợ có hệ số $\alpha_i$ dương.

Nhóm sử dụng [Sequential Minimal Optimization](src/svm_smo.py) (SMO) để giải bài toán đối ngẫu. Mỗi bước cập nhật đồng thời hai hệ số nhằm duy trì ràng buộc $\sum_i\alpha_i y_i=0$. Sau khi hội tụ, mô hình sử dụng 2.741 vectơ hỗ trợ trong tổng số 6.558 quan sát huấn luyện.

![Đường biên quyết định của ba hàm nhân trên cùng một mẫu mô phỏng](results/figures/boundaries.png)

*Hình 1. Đường biên quyết định trên 100 điểm mô phỏng hai chiều. Linear tạo đường thẳng, còn Polynomial và RBF tạo đường cong theo phân bố của hai lớp. Các điểm mô phỏng chỉ phục vụ minh họa hình học.*

[Mã giả và ví dụ cập nhật SMO](docs/PSEUDOCODE.md) · [Tính tay ba hàm nhân](docs/KERNELS.md) · [Ưu điểm và hạn chế của SVM](docs/SVM_LIMITS.md)

### 2.2. Thiết kế thực nghiệm

Nhóm chia dữ liệu theo tỷ lệ 80/20 và phân tầng theo nhãn với `seed = 42`. Tập huấn luyện gồm 6.558 quan sát và tập kiểm tra gồm 1.640 quan sát. Trong từng lượt kiểm định chéo, nhóm chỉ dùng phần huấn luyện để tính trung vị thay thế giá trị thiếu, sau đó ước lượng trung bình và độ lệch chuẩn để chuẩn hóa dữ liệu.

Để giới hạn chi phí tính toán, nhóm lấy mẫu phân tầng gồm 650 quan sát từ tập huấn luyện và đánh giá 21 cấu hình bằng kiểm định chéo 5 phần. Tiêu chí lựa chọn chính là Macro F1 vì hai lớp có quy mô khác nhau và mỗi lớp đóng góp trọng số bằng nhau vào chỉ số này. Nếu hai cấu hình có cùng Macro F1, nhóm ưu tiên cấu hình có Accuracy cao hơn.

## 3. Kết quả thực nghiệm

### 3.1. Lựa chọn hàm nhân

Bảng dưới đây trình bày cấu hình có Macro F1 trung bình cao nhất của từng hàm nhân. Độ lệch chuẩn được tính trên 5 phần kiểm định.

| Hàm nhân | Siêu tham số | Accuracy trung bình | Macro F1 trung bình ± độ lệch chuẩn |
|---|---|---:|---:|
| Linear | C = 1 | 79,23% | 0,7726 ± 0,0461 |
| Polynomial | C = 4, γ = 1/64, bậc 3 | **80,31%** | **0,7853 ± 0,0334** |
| RBF | C = 4, γ = 1/64 | 79,54% | 0,7774 ± 0,0476 |

Nhóm chọn Polynomial bậc 3 và huấn luyện lại trên toàn bộ 6.558 quan sát. Chênh lệch Macro F1 giữa các hàm nhân nhỏ so với độ lệch chuẩn qua các phần kiểm định. Kết quả này chưa đủ để kết luận Polynomial luôn có ưu thế. [Bảng 21 cấu hình](results/tables/cv.csv) và [biểu đồ siêu tham số](results/figures/cv.png) trình bày đầy đủ các lần thử.

### 3.2. Hiệu năng trên tập kiểm tra

Mô hình phân loại đúng 1.351 trong 1.640 người. Balanced Accuracy đạt 81,36% và ROC-AUC đạt 0,8910.

| Lớp | Số mẫu | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Chưa từng kết hôn | 1.021 | 86,09% | 85,50% | 85,80% |
| Đã từng kết hôn | 619 | 76,36% | 77,22% | 76,79% |

Trong 626 người được mô hình xếp vào nhóm đã từng kết hôn, 478 người có nhãn thực tế tương ứng (**Precision 76,36%**). Trong 619 người thực sự từng kết hôn, mô hình nhận diện đúng 478 người (**Recall 77,22%**). Như vậy, mô hình xếp nhầm 148 người vào lớp dương và bỏ sót 141 người thuộc lớp này.

![Ma trận nhầm lẫn và Macro F1 theo tập đặc trưng](results/figures/test.png)

*Hình 2. Hàng của ma trận biểu thị nhãn thực tế, cột biểu thị nhãn dự đoán. Biểu đồ bên phải thể hiện Macro F1 khi thay đổi tập đặc trưng.*

### 3.3. Đóng góp của tuổi và các đặc trưng bổ sung

Nhóm giữ nguyên tập kiểm tra và siêu tham số, sau đó huấn luyện lại SVM với ba tập đặc trưng. Precision và Recall trong bảng dưới đây được tính cho lớp đã từng kết hôn.

| Tập đặc trưng | Accuracy | Precision | Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Chỉ tuổi | 82,13% | 75,55% | **77,87%** | 81,10% |
| 15 biến còn lại | 72,32% | 68,88% | 48,63% | 68,30% |
| Đủ 16 biến | **82,38%** | **76,36%** | 77,22% | **81,29%** |

Khi bổ sung 15 biến vào mô hình chỉ dùng tuổi, số dương giả giảm từ 156 xuống 148, trong khi số âm giả tăng từ 137 lên 141. Mức tăng Accuracy khoảng 0,24 điểm phần trăm đi kèm với mức giảm Recall khoảng 0,65 điểm phần trăm. Khi loại tuổi, Recall giảm xuống 48,63%.

## 4. Kết luận và giới hạn nghiên cứu

Trong mẫu RWAS, tuổi cung cấp phần lớn thông tin phân loại. Việc bổ sung các biến xã hội, gia đình và tính cách giúp giảm số dương giả nhưng chưa cho thấy cải thiện nhất quán trên các chỉ số đánh giá. Thiết kế cắt ngang chỉ cho phép phân tích mối liên hệ tại thời điểm khảo sát, không cho phép suy luận nguyên nhân hay dự báo hôn nhân tương lai.

Người tham gia tự nguyện trả lời khảo sát trực tuyến nên kết quả có thể không đại diện cho dân số chung. Quy mô mẫu dùng để lựa chọn siêu tham số còn hạn chế. Nhóm cũng đã xem kết quả trên tập kiểm tra trong giai đoạn thăm dò, do đó cần một mẫu độc lập để đánh giá khả năng khái quát của mô hình.

## 5. Tái lập thực nghiệm

[Notebook](SVM_Kernel_Final.ipynb) tích hợp toàn bộ mã nguồn và kết quả. Trên Google Colab, chọn **Runtime → Run all** để chạy từ đầu. Chương trình đọc dữ liệu từ Google Drive và kiểm tra SHA-256 của tệp ZIP. Nguồn dự phòng là [bản RWAS do OpenPsychometrics công bố](https://openpsychometrics.org/_rawdata/RWAS.zip).

Để chạy trên máy cá nhân, thực hiện các lệnh sau tại thư mục gốc của kho mã nguồn.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py
```

Khi chạy ngoại tuyến, biến môi trường `RWAS_ZIP` chỉ định đường dẫn đến tệp gốc. Chương trình xuất [bảng kết quả](results/tables/), [biểu đồ](results/figures/) và tệp dữ liệu đã xử lý `results/processed/RWAS_processed.zip`.

Nhóm tự cài đặt [tiền xử lý và chia tập](src/preprocessing.py), [hàm nhân](src/kernels.py), [SMO](src/svm_smo.py), [tìm siêu tham số](src/experiments.py) và [các chỉ số đánh giá](src/metrics.py). Mô-đun [kiểm chứng](src/validation.py) sử dụng scikit-learn để đối chiếu sau khi mô hình đã dự đoán. Hai cách triển khai cho cùng nhãn trên 1.640 quan sát kiểm tra.
