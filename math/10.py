import numpy as np
from scipy import stats

rng = np.random.default_rng(0)

# 1) 置信区覆盖率：重复抽样，看多少区间包含真实均值
mu_true = 10.0
sigma = 2.0
n = 30
n_repeat = 1000
alpha = 0.05    # 显著性水平 → 置信水平 95%

cover = 0
for _ in range(n_repeat):
    sample = rng.normal(mu_true, sigma, n)
    mean = sample.mean()
    se = sample.std(ddof=1) / np.sqrt(n)    # ddof=1使用无偏样本方差
    t_crit = stats.t.ppf(1 - alpha / 2, df=n - 1)   # t分布位数
    low = mean - t_crit * se
    high = mean + t_crit * se
    if low <= mu_true <= high:
        cover += 1

print(f"coverage: {cover / n_repeat:.3f} (expected {1 - alpha:.2f})")

# 2） p 值分布：H0为真时，p 值应近似均匀分布
p_values = []
for _ in range(2000):
    sample = rng.normal(0.0, 1.0, 20)
    t_stat, p = stats.ttest_1samp(sample, 0, 0) # 取t统计量与p值
    p_values.append(p)

p_values = np.array(p_values)
print(f"P(p < 0.05) = {(p_values < 0.05).mean():.3f} (expected 0.05)") # 布尔数组求均值->满足条件的比例
print(f"P(p < 0.10) = {(p_values < 0.10).mean():.3f} (expected 0.10)")

# 3) 双样本 t 检验：效应量与显著性
for effect in [0.0, 0.3, 0.5, 1.0]:
    rejections = 0
    for _ in range(500):
        a = rng.normal(0.0, 1.0, 30)
        b = rng.normal(effect, 1.0, 30)
        t_stat, p = stats.ttest_ind(a, b, equal_var=False)  # 独立两样本 t 检验；Welch t 检验（不假设方差相等）
        if p < 0.05:
            rejections += 1
    print(f"effect={effect:.1f}: rejection rate={rejections / 500:.3f}") # 预期为effect时，30个样本能代表结果的概率

# 4) 大样本下小效应也显著
for n in [30, 300, 3000]:
    a = rng.normal(0.0, 1.0, n)
    b = rng.normal(0.1, 1.0, n)
    t_stat, p = stats.ttest_ind(a, b, equal_var=False)
    diff = b.mean() - a.mean()
    print(f"n={n:4d}: diff={diff:.3f}, p={p:.4f}")

# 5) 置信区间与假设检验的等价性
sample = rng.normal(0.5, 1.0, 50)
ci = stats.t.interval(0.95, df=len(sample) - 1, # 用 t 分布算 95% 置信区间
                      loc=sample.mean(),    # 中心 = 样本均值
                      scale=stats.sem(sample))  # 尺度 = 标准误
t_stat, p = stats.ttest_1samp(sample, 0.0)
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}], p={p:.2e}")
