import sys, gc

# 1) 名字绑定与对象身份
a = [1, 2, 3]
b = a
print("id 相同：", id(a) == id(b), " is:", a is b)
b.append(4)
print("a =", a) # a也变了

# 2) 不可变与可变在 += 上的差别
x = [1, 2]; y = x
x += [3]
print("list += :", x, y, x is y) # 同一个对象
t = (1, 2); u = t
t += (3, )
print("tuple +=:", t, u, t is u) # 新建对象

# 3) 小整数缓存与字符串驻留（不要依赖）
a, b = int("257"), 257
print(256 is 256, a is b) # True False（257 不在小整数缓存里）
print(sys.getrefcount(a)) # 引用计数（含临时参数）

# 4) 整数不溢出，浮点有误差
print(10**30 + 1 == 10**30 + 1)
print(2**53, 2**53 + 1)              # 浮点无法精确表示 2^53+1
print(0.1 + 0.2 == 0.3, 0.1 + 0.2)   # False 0.30000000000000004

# 5) 循环引用与 GC
class Node:
    pass
n1, n2 = Node(), Node()
n1.next = n2; n2.next = n1
del n1, n2
print("gc 收集数:", gc.collect())

# 6) str 与 bytes
s = "你好"
b = s.encode("utf-8")
print(len(s), len(b), b.decode("utf-8") == s)