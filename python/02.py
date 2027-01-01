# 1) 默认参数只求值一次
def add(item, acc=[]):
    acc.append(item); return acc
print(add(1), add(2))

# 2) 传参是对象引用
def modify(lst): lst.append(0)
def rebind(lst): lst = [9]
a = [1]; modify(a); print(a); rebind(a); print(a)

# 3) LEGB 与 nonlocal
x = 0
def outer():
    x = 1
    def inner():
        nonlocal x
        x += 1
        return x
    return inner()
print(outer(), x)

# 4) 循环变量延迟绑定
funcs = [lambda: i for i in range(3)]
print([f() for f in funcs])                 # [2, 2, 2]
funcs = [lambda i=i: i for i in range(3)]
print([f() for f in funcs])                 # [0, 1, 2]

# 5) for-else
for n in (2, 3, 4):
    if n % 2 == 0: break
else:
    print("no even")                        # 不打印

# 6) 生成器表达式惰性
import sys
gen = (i * i for i in range(10**6))
print("gen object size:", sys.getsizeof(gen)) # 获取的是生成器对象本身大小

# 7) try/except/else/finally 顺序
def f():
    try:
        return "try" # 记为待返回值，但不会立即返回
    except Exception:
        return "except"
    else:
        return "else"
    finally:    # 必须执行finally后才返回
        print("finally runs")
        # return "finally" # 如果finally有返回值，会覆盖之前的try
print(f())

# 8) EAFP vs LBYL
d = {"a": 1}
try:
    v = d["b"]
except KeyError:
    v = 0
print(v)