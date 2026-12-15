"""Nhúng bản nguồn các module vào notebook để chạy độc lập trên Colab."""
import ast
import os
import re
from pathlib import Path

import nbformat as nb

os.chdir(Path(__file__).resolve().parent)
b=nb.v4.new_notebook(metadata={'kernelspec':{'name': 'python3','display_name': 'Python 3','language': 'python'}})
def md(s):
    b.cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s):
    b.cells.append(nb.v4.new_code_cell(s.strip()))
def embedded(name):
    # Notebook dùng chung phần import, giữ sklearn ở bước đối chứng cuối.
    text=Path('src/'+name+'.py').read_text('utf-8-sig')
    lines=text.splitlines()
    for node in ast.parse(text).body:
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            if isinstance(node,ast.ImportFrom) and (node.module or '').startswith('sklearn'):
                continue
            for i in range(node.lineno-1,node.end_lineno):
                lines[i]=''
    return re.sub(r"\n{4,}", "\n\n\n", chr(10).join(lines).strip())

def module(name):
    code('# src/'+name+'.py'+chr(10)+embedded(name))

def doc(name):
    return Path('docs/'+name+'.md').read_text('utf-8-sig')
intro,rest=doc('DATA_DICTIONARY').split('## 2 ·')
eda,prep=rest.split('## 3 ·')
md(intro)
code("""import hashlib
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from threadpoolctl import threadpool_limits
""")
module('data_loader')
code("""raw,book,source=load_raw()
print(source,'· SHA-256 khớp ·',raw.shape)
print(next(line for line in book.splitlines() if line.startswith('married')))""")
md('## 2 ·'+eda)
module('preprocessing')
code("""X,y,audit=clean(raw)
display(audit.T)
print('Hai lớp −1, +1', np.unique(y,return_counts=True)[1])""")
# Tách các hàm vẽ theo phần trình bày.
vis=embedded('visualization')
head,toy=vis.split('def plot_toy')
toy,rest=toy.split('def plot_results')
results,rest=rest.split('def plot_cv')
chart,curve=rest.split('def plot_roc')
code(head+'\nplot_eda(X,y)\nplt.show()')
md('## 3 ·'+prep)
code("""A=X.to_numpy(float)
train,test=split_indices(y,int(.8*len(y)))
keys=pd.util.hash_pandas_object(X,index=False).to_numpy()
assert not np.isin(keys[train],keys[test]).any()
U,V=scale_pair(A[train],A[test])
yt,ye=y[train],y[test]
assert np.isfinite(V).all() and np.allclose(U.mean(0),0,atol=1e-8)
print('Train', U.shape, '· Test', V.shape)""")
md('### 3.1 · Lưu dữ liệu sau xử lý\nTệp results/processed/RWAS_processed.zip chứa bảng đã điền thiếu, hai tập chuẩn hóa và các tham số tính trên tập huấn luyện. Trên Colab, tệp nằm trong phiên chạy tạm thời. Quy trình kiểm định chéo vẫn bắt đầu từ dữ liệu chưa điền thiếu.')
module('export_data')
code("processed_zip = export_processed('results/processed', X, y, train, test, U, V)\nprint(processed_zip)")
md(doc('PSEUDOCODE'))
module('kernels')
module('svm_smo')
code('def plot_toy'+toy+'\nplot_toy()\nplt.show()')
md(doc('KERNELS'))
module('boundaries')
code("""example = manual_examples()
np.testing.assert_allclose(list(example.values()), [4, 9, np.exp(-2)])
print({k: round(v,4) for k,v in example.items()})
plot_boundaries()
plt.show()""")
md('Linear chỉ tạo đường thẳng nên khó tách hai dải điểm cong. Polynomial bậc 3 và RBF uốn theo hai dải điểm. Trên RWAS, nhóm lựa chọn kernel bằng kiểm định chéo.')
md(doc('SVM_LIMITS'))
md("""## 5 · Lựa chọn hàm nhân và siêu tham số
Nhóm đánh giá 21 cấu hình bằng kiểm định chéo phân tầng 5 phần trên cùng 650 quan sát lấy từ tập huấn luyện, sau đó ước lượng lại mô hình trên toàn bộ 6.558 quan sát. Dùng ngưỡng KKT 0,001 khi tìm tham số và 0,0001 ở lần huấn luyện cuối.

Tiêu chí xếp hạng là Macro F1 rồi Accuracy. Mỗi lớp có trọng số ngang nhau. C lớn phạt vi phạm lề nặng hơn. Gamma điều chỉnh độ rộng ảnh hưởng của RBF hoặc hệ số của tích vô hướng với Polynomial.""")
module('metrics')
module('experiments')
code("""cv,cfg=search(A,y,train)
best=cv.drop_duplicates('kernel').copy()
best['degree'] = [str(int(d)) if k == 'poly' else '—' for k,d in zip(best.kernel,best.degree)]
best['gamma'] = ['—' if k == 'linear' else f'{g:g}' for k,g in zip(best.kernel,best.gamma)]
display(best[['kernel','C','gamma','degree','Accuracy','MacroF1','SD']].round(5))
print('SD đo độ lệch chuẩn của Macro F1. Dấu — biểu thị tham số không áp dụng.')""")
code('def plot_cv'+chart+'\nplot_cv(cv)\nplt.show()')
md("""### Huấn luyện mô hình được chọn
Polynomial bậc 3 với C = 4 và γ = 1/64 đạt Macro F1 trung bình 0,7853, tiếp theo là RBF (0,7774) và Linear (0,7726). Chênh lệch nhỏ so với độ lệch chuẩn giữa các phần kiểm định. Đây là tiêu chí chọn cấu hình trong phạm vi thí nghiệm, chưa cho thấy ưu thế có ý nghĩa thống kê.""")
code("""model,runs=final_models(U,V,yt,cfg)
pred=runs['Đủ 16 biến']
print(cfg, '· Bước SMO',model.steps,'· Support vectors',len(model.support),'· Gap',model.gap)""")

overview, definitions, design, interpretation, ranking = doc('EVALUATION').split('\n---\n')
md(overview)
code("""summary=pd.DataFrame({k:evaluate(ye,p) for k,p in runs.items()}).T
cm=confusion(ye,pred)
tn,fp,fn,tp=cm.ravel()
report=pd.DataFrame(class_report(ye,pred)).set_index('Class')
display(report.style.format({'Precision':'{:.2%}', 'Recall':'{:.2%}', 'F1':'{:.2%}'}))
print(f'Precision = {tp}/{tp+fp} = {tp/(tp+fp):.2%} · Recall = {tp}/{tp+fn} = {tp/(tp+fn):.2%}')""")
code('def plot_results'+results+'\nplot_results(cm,summary)\nplt.show()')
md(definitions)
md(design)
code("""display((100*summary).round(2).rename_axis('Đơn vị %'))
errors=pd.DataFrame([confusion(ye,p).ravel() for p in runs.values()],
                    index=summary.index,columns=['TN','FP','FN','TP'])
display(errors)""")
md(interpretation)
md(ranking)
code('def plot_roc'+curve+'\nplot_roc(roc(ye,model.decision_function(V)))\nplt.show()')
md('### 6.5 · Kiểm chứng cài đặt thuật toán\nVới cùng dữ liệu và siêu tham số, nhóm đối chiếu nhãn dự đoán của SMO với SVC. Kiểm tra này đánh giá tính nhất quán của hai cách triển khai trên tập mẫu đang xét.')
module('validation')
code("""agreement=validate(U,yt,V,ye,model,pred)
print(f'Tỷ lệ trùng nhãn với SVC {agreement:.2%}')""")
md(doc('CONCLUSION'))
nb.validate(b)
nb.write(b,'SVM_Kernel_Final.ipynb')
