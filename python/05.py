import time
from functools import partial, lru_cache, wraps

# 1) 函数对象与高阶函数
def add(a, b): return a + b
f = add
print(callable(add), f(1, 2), sorted(["aa", "b", "ccc"], key = len))

# 2) partial
def power(base, exp): return base ** exp
print(partial(power, exp=2)(3))

# 3) 闭包与 nonlocal
def counter():
    n = 0
    def inc():
        nonlocal n
        n += 1
        return n
    return inc
c = counter(); print(c(), c())

# 4) 循环变量延迟绑定
fs = [lambda: i for i in range(3)]
print([g() for g in fs])

# 5) 装饰器与 wraps
def log_calls(func):
    @wraps(func) # "伪装"成func
    def wrapper(*a, **k):
        print("call", func.__name__)
        return func(*a, **k)
    return wrapper

@log_calls
def hello(x): return x * 2
print(hello(3), hello.__name__)

# 6) 参数化装饰器与叠序
def tag(name):
    def deco(func):
        @wraps(func)
        def wrapper(*a, **k):
            print(f"<{name}>")
            return func(*a, **k)
        return wrapper
    return deco

@tag("outer")
@tag("inner")
def work(): return 1
print(work())