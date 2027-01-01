
from collections import Counter, defaultdict, deque
import bisect

# 1) 切片与切片赋值
a = [0, 1, 2, 3, 4, 5]
print(a[1:4], a[::-1], a[::2])
a[1:4] = [10, 20]
print(a)                      # [0, 10, 20, 4, 5]

# 2) 稳定排序与多键
rows = [("b", 2), ("a", 1), ("c", 2), ("d", 1)]
rows.sort(key=lambda r: r[1])            # 主键第 2 列，稳定
print(rows)
rows.sort(key=lambda r: (r[1], r[0]))
print(rows)

# 3) 切片是浅拷贝
m = [[1, 2], [3, 4]]
n = m[:]
n[0].append(9)
print(m)                       # 内部列表同一对象，m 也变了

# 4) dict / set
d = {"a": 1}
print(d.get("b", 0))
s1, s2 = {1, 2, 3}, {2, 3, 4}
print(s1 & s2, s1 | s2, s1 ^ s2)
print(frozenset([1, 2]) == {1, 2})   # == 对集合比较的是元素，不看类型、也不看可变性
try:
    hash([1, 2])
except TypeError as e:
    print("不可哈希:", e)

# 5) collections
c = Counter("abracadabra")
print(c.most_common(2))
dd = defaultdict(list); dd["x"].append(1); print(dd)
dq = deque([1, 2]); dq.appendleft(0); dq.pop(); print(dq) # 左边加0右边弹出

# 6) bisect
xs = [1, 3, 5, 7]
print(bisect.bisect_left(xs, 4))
bisect.insort(xs, 4); print(xs)

# 7) 字节序列
b = bytearray(b"abc"); b[0] = ord("A") # ord("A")=65 → bytearray(b'Abc')
mv = memoryview(b)
print(bytes(mv[1:]), mv[1:].tobytes()) # 效果一样