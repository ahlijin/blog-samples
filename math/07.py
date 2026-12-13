import numpy as np

# 1) 疾病监测：计算后验概率
p_disease = 0.001 # 先验：患病率
p_pos_given_disease = 0.99  # 灵敏度
p_net_given_healthy = 0.99  # 特异度
p_pos_given_healthy = 1 - p_net_given_healthy

p_pos = p_pos_given_disease * p_disease + p_pos_given_healthy * (1 - p_disease)
p_disease_given_pos = p_pos_given_disease * p_disease / p_pos

print("P(阳性) =", p_pos)
print("P(阳性 | 病) =", p_pos_given_disease)
print("P(病 | 阳性) =", p_disease_given_pos)

# 2) 改变先验，观察后验变化
for prior in [0.001, 0.01, 0.1, 0.5]:
    p_pos = p_pos_given_disease * prior + p_pos_given_healthy * (1 - prior)
    posterior = p_pos_given_disease * prior / p_pos
    print(f"prior={prior:.3f} -> posterior={posterior:.4f}")

# 3) 两次独立检测：贝叶斯更新
# 第一次阳性后的后验作为第二次的先验
prior = 0.001
for i in range(3):
    p_pos = p_pos_given_disease * prior + p_pos_given_healthy * (1 - prior)
    posterior = p_pos_given_disease * prior / p_pos
    print(f"test {i+1}: prior={prior:.6f}, posterior={posterior:.6f}")
    prior = posterior

# 4) 朴素贝叶斯：离散特征模拟
# 两个类别，三个二值特征
p_c = np.array([0.6, 0.4]) # P(c1)=0.6, P(c2)=0.4
# P(x1|c1)=0.8, P(x1|c2)=0.2 ...
p_feat_given_c = np.array([[0.8, 0.3, 0.5], [0.2, 0.7, 0.4]])
x = np.array([1, 0, 1]) # 待分类样本
# 使用log防止连乘下溢，并把乘法边变成加法，方便计算；二值特征，分别代入xi=1和xi=0；sum(axis=1) 行求和
log_posterior = np.log(p_c) + (x * np.log(p_feat_given_c) + (1 - x) * np.log(1 - p_feat_given_c)).sum(axis=1)
# 归一化
posterior = np.exp(log_posterior - log_posterior.max())
posterior /= posterior.sum()
print("naive bayes posterior:", posterior)
print("predicted class:", np.argmax(posterior))