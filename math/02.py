import numpy as np
from scipy.spatial.transform import Rotation as R

def T(Rm, t):
    M = np.eye(4); M[:3, :3] = Rm; M[:3, 3] = t; return M

# 1) 复合不可交换
rx = R.from_euler('x', 90, degrees=True).as_matrix() # 绕x旋转90°
rz = R.from_euler('z', 90, degrees=True).as_matrix() # 绕z旋转90°
print("Rx@Rz =\n", np.round(rx @ rz, 3))
print("Rz@Rx =\n", np.round(rz @ rx, 3))

# 2) Rodrigues 与 scipy 一致
k = np.array([0., 0., 1.]); th = np.pi / 3
K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
Rod = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K) # Rodrigues 计算旋转矩阵
print("Rodrigues 与 scipy 偏差 =", np.abs(Rod - R.from_rotvec(k * th).as_matrix()).max())

# 3) 点的 w=1 参与平移，方向的 w=0 不参与
M = T(rz, np.array([1., 2., 3.]))
print("点  ", M @ np.array([0, 0, 0, 1.]))
print("方向", M @ np.array([1., 0., 0, 0.]))

# 4) 逆的闭式
Rt = rz.T
Minv_closed = T(Rt, -Rt @ np.array([1., 2., 3.]))
print("闭式逆与 linalg.inv 偏差 =", np.abs(Minv_closed - np.linalg.inv(M)).max())

# 5) 四元数复合与矩阵复合一致（同一个旋转的两种表示，scipy 的 q1 * q2 即四元数乘法）
q1 = R.from_euler('z', 30, degrees=True)
q2 = R.from_euler('x', 45, degrees=True)
q12 = q1 * q2
print("矩阵复合成 = \n", q12.as_matrix().round(4))
print("四元数 xyzw =", q12.as_quat().round(4))

# 6) 姿态距离（最小旋转角，||​log(q1^−1​ * q2​)||）
print("两姿态夹角 =", np.degrees((q1.inv() * q2).magnitude()).round(4), "度")