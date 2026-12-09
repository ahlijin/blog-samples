import numpy as np
from scipy.linalg import null_space

A = np.array([[0., -1.], [1., 0.]]) # 旋转90°
B = np.array([[2., 0.], [0., 1.]])  # x方向拉伸2倍
v = np.array([1., 0.])

# 1) 列是基向量的像
print("A@e1 =", A @ np.array([1., 0.]), "第一列 =", A[:, 0])
print("A@e2 =", A @ np.array([0., 1.]), "第二列 =", A[:, 1])

# 2) 乘法是复合，且顺序不可交换
print("(AB)v =", A @ B @ v, " A(Bv) = ", A @ (B @ v))
print("AB =\n", A @ B, "\nBA=\n", B @ A)

# 3) 行列式是面积缩放倍数
print("det(B) = ", np.linalg.det(B), " 单位面积为 2")
print("det(A) = ", round(np.linalg.det(A), 6), " 旋转不改变面积")

# 4) 正交矩阵保持长度
print("|v| =", np.linalg.norm(v), " |Av| =", np.linalg.norm(A @ v))

# 5) 零空间：降维矩阵将e2映射为零
C = np.array([[1., 0.], [0., 0.]])
print("rank(C) =", np.linalg.matrix_rank(C), " det(C) =", np.linalg.det(C))
print("C@e2 =", C @ np.array([0., 1.]))
print("零空间基 =\n", null_space(C))

# 6) 正交投影与残差
a, b = np.array([3., 2.]), np.array([1., 0.])
proj = (a @ b) / (b @ b) * b
print("投影 =", proj, " 残差 =", a - proj, " 与b的内积 =", (a - proj) @ b)