from itertools import islice, groupby, chain

# 1) 迭代协议与 StopIteration
it = iter([1, 2])
print(next(it), next(it))
try:
    next(it)
except StopIteration:
    print("耗尽")

# 2) 生成器函数延迟执行
def gen():
    print("enter")
    yield 1
    yield 2
g = gen()
print("created")
print(next(g))

# 3) 生成器表达式与内存
import sys
lst = [x * x for x in range(100000)]
ge = (x * x for x in range(100000))
print(len(lst), sys.getsizeof(lst), sys.getsizeof(ge))

# 4) send / yield from
def echo():
    v = None
    while True:
        v = yield v

e = echo(); next(e)
print(e.send("hi"))
e.close()

def flatten(groups):
    for g in groups:
        yield from g
print(list(flatten([[1, 2], [3]])))

# 5) itertools
print(list(islice("abcdef", 1, 5, 2)))
print(list(chain([1], [2, 3])))
data = [("a", 1), ("a", 2), ("b", 3)]
print([(k, len(list(v))) for k, v in groupby(data, key=lambda t: t[0])]) # group产出：('a', <iterator over ('a',1), ('a',2)>), ('b', <iterator over ('b',3)>)
# groupby 要求有序，只把相邻的相同 key 归一组，下面这个会得到两个分组
unsorted = [("a", 1), ("b", 2), ("a", 3)]
print([(k, len(list(v))) for k, v in groupby(unsorted, key=lambda t: t[0])])

