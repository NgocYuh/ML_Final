## 4 · Tự xây dựng SVM bằng NumPy

SVM chọn siêu phẳng có lề rộng, đồng thời phạt các điểm vi phạm lề với hệ số $C$. Kernel cho phép tính tích vô hướng trong không gian đặc trưng mà không cần dựng từng tọa độ mới.

$$K_L(x,z)=x^\top z,\quad K_P(x,z)=(1+\gamma x^\top z)^d,\quad K_R(x,z)=e^{-\gamma\|x-z\|^2}$$

SMO tối đa hóa hàm đối ngẫu

$$W(\alpha)=\sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_j y_i y_j K_{ij},\qquad 0\leq\alpha_i\leq C,\quad\sum_i\alpha_i y_i=0.$$

### Mã giả · Mỗi bước thay đổi hai hệ số

    Nhận X, y ∈ {−1,+1}, kernel, C và ngưỡng ε
    K ← ma trận kernel, α ← 0, h ← y
    Lặp cho tới giới hạn số bước
        Chọn i có h lớn nhất trong số điểm cho phép tăng αᵢ yᵢ
        Tính gap = hᵢ − h nhỏ nhất trong nhóm cho phép giảm αⱼ yⱼ
        Nếu gap < ε thì dừng
        Với mỗi j khả thi, tính bước δ tốt nhất trong khoảng cho phép
        Chọn j có mức tăng W lớn nhất
        αᵢ ← αᵢ + yᵢ δ, αⱼ ← αⱼ − yⱼ δ
        h ← h − δ (Kᵢ − Kⱼ)
    Tính b ở giữa hai cận KKT, giữ những điểm có α > 0
    Dự đoán theo dấu của tổng αᵢ yᵢ K(xᵢ,x) cộng b

### Chạy tay một bước SMO

Chọn $x_1=(1,1), y_1=-1$ và $x_2=(3,1), y_2=+1$, kernel Linear, $C=1$.

$$K=\begin{bmatrix}2&4\\4&10\end{bmatrix},\quad h=(-1,1),\quad i=2,\ j=1.$$

Độ cong $10+2-2(4)=4$. Bước $\delta=\min(1,1,(1-(-1))/4)=0.5$. Hai hệ số cùng tăng lên 0,5 và tổng có dấu vẫn bằng 0.

$w=0.5(x_2-x_1)=(1,0)$, $b=-2$. Đường quyết định là $x_1=2$ theo tọa độ ngang. Với điểm $(4,2)$, điểm quyết định bằng $4-2=2>0$, nên dự đoán lớp $+1$. Ví dụ hình học này chỉ minh họa thuật toán.
