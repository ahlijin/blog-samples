# 1) 注解只是元数据
def add(a: int, b: int) -> int:
    return a + b
print(add.__annotations__)
print(add("a", "b"))          # type: ignore # 运行时照样执行字符串拼接

# 2) 内置泛型与联合
def f(xs: list[int], flag: bool | None = None) -> dict[str, int]:
    return {"n": len(xs)}

# 3) TypeVar
from typing import TypeVar
T = TypeVar("T")
def head(xs: list[T]) -> T:
    return xs[0]
print(head([1, 2]), head(["a"]))

# 4) Protocol
from typing import Protocol, runtime_checkable
@runtime_checkable
class Greeter(Protocol):
    def greet(self) -> str: ...

class Hi:
    def greet(self) -> str: return "hi"

print(isinstance(Hi(), Greeter))

# 5) dataclass 与 TypedDict
from dataclasses import dataclass
@dataclass
class P:
    x: float
    y: float = 0.0
print(P(1))

from typing import TypedDict
class Row(TypedDict):
    id: int
    name: str
r: Row = {"id": 1, "name": "a"}