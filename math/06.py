import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# 1) 离散分布
n_samples = 100000
bernoulli = rng.binomial(1, 0.3, n_samples)
binomial = rng.binomial(10, 0.3, n_samples)
poisson = rng.poisson(4.0, n_samples)

print("Bernoulli: mean=%.3f, var=%.3f (theory %.3f, %.3f)" % (bernoulli.mean(), bernoulli.var(), 0.3, 0.3 * 0.7))
print("Binomial: mean=%.3f, var=%.3f (theory %.3f, %.3f)" % (binomial.mean(), binomial.var(), 3.0, 3.0 * 0.7))
print("Poisson: mean=%.3f, var=%.3f (theory %.3f, %.3f)" % (poisson.mean(), poisson.var(), 4.0, 4.0))

# 2) 连续分布
uniform = rng.uniform(-1, 1, n_samples)
normal = rng.normal(0, 1, n_samples)
exponential = rng.exponential(1.0, n_samples)

print("Uniform(-1, 1): mean=%.3f, var=%.3f (theory 0, %.3f)" % (uniform.mean(), uniform.var(), 1/3))
print("Normal(0,1):   mean=%.3f, var=%.3f (theory 0, 1)" % (normal.mean(), normal.var()))
print("Exponential(1): mean=%.3f, var=%.3f (theory 1, 1)" % (exponential.mean(), exponential.var()))

# 3) 样本量对经验分布的影响
for n in [100, 1000, 10000]:
    sample = rng.normal(0, 1, n)
    print(f"n={n:5d}: sample mean={sample.mean():.4f}, sample var={sample.var():.4f}")

# 4) 相关系数与非线性关系
x = rng.normal(0, 1, 5000)
y_linear = 2 * x + rng.normal(0, 0.5, 5000)
y_quad = x**2 + rng.normal(0, 0.5, 5000)

print("corr(x, 2x+noise):", np.corrcoef(x, y_linear)[0, 1]) # corrcoef() 相关系数
print("corr(x, x^2+noise):", np.corrcoef(x, y_quad)[0, 1])
