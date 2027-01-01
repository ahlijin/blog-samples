import copy, sys, gc, weakref

# 1) 别名与引用计数
a = [1, 2]
b = a
print(a is b, sys.getrefcount(a))
b.append(3)
print(a)

# 2) == 与 is
print([1, 2] == [1, 2], [1, 2] is [1, 2])
x = Node = None
print(x is None)

# 3) 浅拷贝与深拷贝
m = [[1, 2], [3, 4]]
shallow = m[:]
deep = copy.deepcopy(m)
m[0].append(9)
print(shallow[0], deep[0])

# 4) 不可变容器内的可变对象
t = ([1], [2])
t2 = tuple(t)
t[0].append(9)
print(t2)                     # 外层元组共享内层 list

# 5) 默认参数陷阱
def add(item, acc=[]):
    acc.append(item); return acc
print(add(1), add(2))

# 6) 循环引用与 GC
class N: pass
n1, n2 = N(), N()
n1.other = n2; n2.other = n1
del n1, n2
print("gc:", gc.collect())

# 7) 弱引用
class P: pass
p = P(); r = weakref.ref(p)
print(r() is p)
del p
print(r() is None)