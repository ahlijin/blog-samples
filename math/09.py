import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# 1) 大数定律：样本均值随n收敛
mu = 2.0
for n in [10, 100, 1000, 10000, 100000]:
    samples = rng.normal(mu, 1.0, size=(1000, n))
    means = samples.mean(axis=1)
    print(f"n={n:6d}: mean={means.mean():.4f}, std={means.std():.4f}, expected std={1.0/np.sqrt(n):.4f}")

# 2) 中心极限定理：不同原始分布，样本均值趋于高斯
distributions = {
    "uniform": lambda n: rng.uniform(0, 1, n),
    "exponential": lambda n: rng.exponential(1.0, n),
    "bernoulli": lambda n: rng.binomial(1, 0.3, n),
}

fig, axes = plt.subplots(1, 3, figsize=(12, 3))
n = 100
n_repeat = 5000

for ax, (name, gen) in zip(axes, distributions.items()):
    means = np.array([gen(n).mean() for _ in range(n_repeat)])
    ax.hist(means, bins=40, density=True) #density归一化
    ax.set_title(f"{name}, n={n}")
plt.tight_layout()
plt.savefig("clt_demo.png", dpi=120)
print("saved clt_demo.png")

# 3) 小样本偏离：指数分布，n很小
for n in [1, 3, 10, 30, 100]:
    means = np.array([rng.exponential(1.0, n).mean() for _ in range(5000)])
    print(f"n={n:4d}: mean={means.mean():.3f}, std={means.std():.3f}, "
          f"skew={np.mean(((means - means.mean()) / means.std())**3):.3f}")

# 4) 柯西分布反例
def cauchy_sample(n):
    return rng.standard_cauchy(n)
for n in [10, 100, 1000, 10000]:
    means = np.array([cauchy_sample(n).mean() for _ in range(2000)])
    print(f"Cauchy n={n:5d}: mean of means={means.mean():.3f}, "
          f"std of means={means.std():.3f}, max={means.max():.3f}")