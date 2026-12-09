import numpy as np

rng = np.random.default_rng(0)
A = rng.normal(size=(6, 4))

# 1) SVD分解和重构
U, s, Vt = np.linalg.svd(A, full_matrices=False)
print("奇异值 =", np.round(s, 3))
print("重构误差 =", np.abs(U @ np.diag(s) @ Vt - A).max())

# 2) 奇异值与特征值的关系：s^2 是 A^T A 的特征值
print("s^2 =", np.round(s ** 2, 3))
print("eig(A^T A) =", np.round(np.linalg.eigvalsh(A.T @ A)[::-1], 3)) # linalg.eigvalsh() 对实对称矩阵求特征值，返回升序

# 3) 条件数与数值秩
B = np.array([[1., 1.], [1., 1. + 1e-16]])
print("cond(B) =", f"{np.linalg.cond(B):.2e}", " 数值秩 =", np.linalg.matrix_rank(B)) # linalg.cond() 2-范数条件数

# 4) 伪逆：超定方程的最小二乘解，与正规方程对比
m, n = 50, 3
X = rng.normal(size=(m, n))
y = X @ np.array([1., -2., 0.5]) + rng.normal(scale=0.01, size=m) # 真实系数β为(1,−2,0.5).T，y由Xβ加少量噪声生成，噪声标准差0.01
print("pinv 解 =", np.round(np.linalg.pinv(X) @ y, 3)) # β的伪逆解，linalg.pinv()求伪逆
print("正规方程解 =", np.round(np.linalg.solve(X.T @ X, X.T @ y), 3)) # 解正规方程，X.T@X@β=X.T@y
print("条件数 X / X'X =", f"{np.linalg.cond(X):.1f} / {np.linalg.cond(X.T @ X):.1f}") # 两个条件数κ(X)和κ(X.T@X)

# 5) 欠定方程的最小范数解
X2, y2 = rng.normal(size=(2, 5)), np.array([1., 1.])
print("最小范数解范数 =", round(np.linalg.norm(np.linalg.pinv(X2) @ y2), 4)) # linalg.norm()2-范数（欧氏长度）

# 6) 低秩近似
for k in (1, 2, 3):
    Ak = (U[:, :k] * s[:k]) @ Vt[:k] # 秩不超过k的最佳近似（Eckart–Young 定理）
    print(f"k={k} 误差={np.linalg.norm(A - Ak):.3f} 能量占比={s[:k].sum() / s.sum():.2%}")

# 7) 点云平面法向
# np.c_[] 拼接矩阵；uniform(-1, 1, 200) x,y∼U(-1, 1), z=0.1·N(0, 1)
pts = np.c_[rng.uniform(-1, 1, 200), rng.uniform(-1, 1, 200), 0.1 * rng.normal(size=200)]
# pts - pts.mean(0) 去中心化，平移到以质心为原点
w, V = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
print("最小特征值方向（法向） =", np.round(V[:, 0], 3), " 应接近 ±z")

# 8) 旋转矩阵投影回 SO(3)
M = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., -1.]]) + 0.01 * rng.normal(size=(3, 3))
U2, s2, Vt2 = np.linalg.svd(M)
R = U2 @ Vt2 # 投影到正交矩阵
if np.linalg.det(R) < 0: # 修正行列式，保证det=1,R是旋转不是反射
    U2[:, -1] *= -1
    R = U2 @ Vt2
print("投影后正交误差 =", np.abs(R.T @ R -np.eye(3)).max(), " det =", round(np.linalg.det(R), 6))