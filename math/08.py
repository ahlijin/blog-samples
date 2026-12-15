import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# 1) 生成二维高斯样本
mu = np.array([1., 2.])
Sigma = np.array([[2., 1.2], [1.2, 1.]])
samples = rng.multivariate_normal(mu, Sigma, size=5000) # (5000, 2)
print("sample mean:", samples.mean(axis=0))
print("sample cov:", np.cov(samples.T))

# 2) 协方差矩阵的特征分解
eigvals, eigvecs = np.linalg.eigh(Sigma)
print("eigenvalues:", eigvals)
print("eigenvectors:", eigvecs)

# 3) 线性变换下的高斯
A = np.array([[1., 0.5], [0., 2.]])
b = np.array([-1., 0.5])
transformed = samples @ A.T + b
print("transformed sample mean:", transformed.mean(axis=0))
print("theoretical mean:", A @ mu + b)
print("transformed sample cov:", np.cov(transformed.T))
print("theoretical cov:", A @ Sigma @ A.T)

# 4) 条件分布：给定 X2, X1 的条件分布
mu1, mu2 = mu
S11, S12 = Sigma[0, 0], Sigma[0, 1]
S21, S22 = Sigma[1, 0], Sigma[1, 1]
x2 = 2.5
cond_mean = mu1 + S12 / S22 * (x2 - mu2)
cond_var = S11 - S12 * S21 / S22
print(f"condition on X2={x2}:")
print(f"conditional mean={cond_mean:.4f}, conditional var={cond_var:.4f}")

# 5) 从样本中筛选 X2 接近 2.5 的点，验证条件分布
mask = np.abs(samples[:, 1] - x2) < 0.05
subset = samples[mask]
print(f"sample conditional mean={subset[:, 0].mean():.4f}, "
      f"sample conditional var={subset[:, 0].var():.4f}")

# 6) 可视化
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(samples[:, 0], samples[:, 1], s=1, alpha=0.5)
axes[0].set_title("original")
axes[0].axis("equal")

axes[1].scatter(transformed[:, 0], transformed[:, 1], s=1, alpha=0.5)
axes[1].set_title("after linear transform")
axes[1].axis("equal")

plt.tight_layout()
plt.savefig("gaussian_covariance.png", dpi=120)
print("saved gaussian_covariance.png")