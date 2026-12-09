import numpy as np

A = np.array([[2., 1.], [1., 2.]])

# 1) 定义验证：Av =- lambda * v
vals, vecs = np.linalg.eig(A) # linalg.eig() 返回特征值和特征列向量
for lam, v in zip(vals, vecs.T):
    print(f"lambda={lam:.3f} Av-lambda*v 残差={np.abs(A @ v - lam * v).max():.2e}")

# 2) 对角化： A = P L P^-1, A^k = P L^k P^-1
P, L = vecs, np.diag(vals) # diag() 组装对角矩阵
print("重构误差 =", np.abs(P @ L @ np.linalg.inv(P) - A).max()) # linalg.inv() 逆矩阵
print("A^10 对角化 =", np.round(P @ np.diag(vals**10) @ np.linalg.inv(P), 3)[0])
print("A^10 直接乘 =", np.round(np.linalg.matrix_power(A, 10), 3)[0])

# 3) 实对称矩阵谱分解，特征向量正交
S = np.array([[3., 1.], [1., 3.]])
w, Q = np.linalg.eigh(S) # 对称矩阵使用 eigh，返回升序实特征值和彼此正交的特征向量矩阵
print("特征值 =", w, " Q^T Q =\n", np.round(Q.T @ Q, 6))
print("S 重构误差 =", np.abs(Q @ np.diag(w) @ Q.T - S).max())

# 4) 正定判据
print("特征值全正 =", np.all(w > 0))

# 5) 旋转矩阵的复特征值
R = np.array([[0., -1.], [1., 0.]])
print("2D 旋转特征值 =", np.linalg.eigvals(R))

# 6) 协方差主轴
rng = np.random.default_rng(0)
pts = rng.multivariate_normal([0, 0], [[4., 3.], [3., 4.]], size=500) # 多元正态分布样本：均值向量，真实协方差矩阵，样本点数量
w2, Q2 = np.linalg.eigh(np.cov(pts.T)) # cov() 协方差
print("方差（特征值） =", np.round(w2, 2))
print("主轴方向 =\n", np.round(Q2, 3))