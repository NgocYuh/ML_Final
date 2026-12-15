### Cùng hai điểm, ba cách tính độ tương đồng

Dùng lại $x=(1,1)$ và $z=(3,1)$ trong ví dụ SMO. Tích vô hướng là $x^\top z=1\cdot3+1\cdot1=4$. Bình phương khoảng cách là $\|x-z\|^2=(1-3)^2+(1-1)^2=4$.

| Kernel | Thay số với $\gamma=1/2$, $d=2$ | Kết quả |
|---|---|---|
| Linear | $1\cdot3+1\cdot1$ | $4$ |
| Polynomial | $(1+0{,}5\cdot4)^2$ | $9$ |
| RBF | $\exp(-0{,}5\cdot4)$ | $e^{-2}\approx0{,}1353$ |

Các kernel có thang đo khác nhau, nên không thể chọn kernel tốt nhất bằng cách so sánh ba con số này. Giá trị kernel là một thành phần của hàm quyết định. Để dự đoán, cần tổng có trọng số trên các support vectors và hệ số chệch $b$.

### So sánh đường biên quyết định

Ba mô hình dùng chung 100 điểm hai chiều mô phỏng, cùng $C=4$ và cùng thang trục. Mỗi đường đậm là tập điểm có $f(x)=0$. Màu nền biểu thị lớp mô hình dự đoán. Ví dụ này chỉ minh họa hình học, tách riêng khỏi kết quả RWAS ở mục 5–6.
