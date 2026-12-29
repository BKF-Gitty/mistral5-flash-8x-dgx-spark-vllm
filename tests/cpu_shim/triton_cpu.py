"""Run Triton kernels in plain Python: no GPU, no PyTorch, no NumPy.

Covers what the draft-leaf kernels (and vLLM's causal_conv1d_update) use. float32
and bfloat16 values are rounded after every operation; fused multiply-adds are not
modelled. Reading or writing outside a buffer raises, which a GPU would not do.
"""
from __future__ import annotations

import itertools
import math
import struct
import types

INF = float("inf")


def f32(x):
    if x != x or x in (INF, -INF):
        return x
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError:
        return math.copysign(INF, x)


def bf16(x):
    """float32 to bfloat16, ties to even."""
    x = f32(x)
    if x != x or x in (INF, -INF):
        return x
    bits = struct.unpack("I", struct.pack("f", x))[0]
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("f", struct.pack("I", bits))[0]


ROUND = {"f32": f32, "bf16": bf16, "int": int, "bool": bool}


class Buf:
    """A device tensor: flat storage plus its dtype."""

    def __init__(self, data, dtype):
        self.data, self.dtype = [ROUND[dtype](x) for x in data], dtype


class Arr:
    """A Triton tensor or scalar (shape ())."""

    def __init__(self, data, shape=(), dtype="int"):
        self.data, self.shape, self.dtype = data, shape, dtype

    def to(self, dtype):
        return Arr([ROUND[dtype](x) for x in self.data], self.shape, dtype)

    def __bool__(self):
        assert self.shape == (), "`if` on a tensor"
        return bool(self.data[0])

    def __index__(self):
        assert self.shape == () and self.dtype in ("int", "bool")
        return int(self.data[0])

    def __getitem__(self, key):
        dims = iter(self.shape)
        return Arr(self.data, tuple(1 if k is None else next(dims) for k in key), self.dtype)

    def __neg__(self):
        return Arr([-x for x in self.data], self.shape, self.dtype)

    def __invert__(self):
        assert self.dtype == "bool"
        return Arr([not x for x in self.data], self.shape, "bool")


def lift(x):
    if isinstance(x, Arr):
        return x
    return Arr([x], (), "bool" if isinstance(x, bool) else "int" if isinstance(x, int) else "const")


def broadcast(shapes):
    out = []
    for dims in itertools.zip_longest(*(reversed(s) for s in shapes), fillvalue=1):
        wide = {d for d in dims if d != 1}
        assert len(wide) <= 1, shapes
        out.append(wide.pop() if wide else 1)
    return tuple(reversed(out))


def expand(a, shape):
    if a.shape == shape:
        return a.data
    dims = (1,) * (len(shape) - len(a.shape)) + a.shape
    strides, step = [], 1
    for d in reversed(dims):
        strides.append(0 if d == 1 else step)
        step *= d
    strides.reverse()
    return [
        a.data[sum(i * s for i, s in zip(index, strides))]
        for index in itertools.product(*map(range, shape))
    ]


def promote(*arrs):
    kinds = {a.dtype for a in arrs}
    if "f32" in kinds or ("const" in kinds and "bf16" not in kinds):
        return "f32"
    if "bf16" in kinds:
        return "bf16"
    return "bool" if kinds == {"bool"} else "int"


def zipped(fn, *args, dtype=None):
    arrs = [lift(a) for a in args]
    shape = broadcast([a.shape for a in arrs])
    dtype = dtype or promote(*arrs)
    return Arr(
        [ROUND[dtype](fn(*xs)) for xs in zip(*(expand(a, shape) for a in arrs))], shape, dtype
    )


def _op(fn, dtype=None):
    def op(self, other):
        return other.__radd__(self) if isinstance(other, Ptr) else zipped(fn, self, other, dtype=dtype)

    return op


for _name, _fn in {
    "add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
    "truediv": lambda a, b: a / b if b else math.copysign(INF, a), "floordiv": lambda a, b: a // b,
    "mod": lambda a, b: a % b, "and": lambda a, b: a & b, "or": lambda a, b: a | b,
}.items():
    setattr(Arr, f"__{_name}__", _op(_fn))
    setattr(Arr, f"__r{_name}__", _op(lambda a, b, fn=_fn: fn(b, a)))
for _name, _fn in {
    "lt": lambda a, b: a < b, "le": lambda a, b: a <= b, "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b, "eq": lambda a, b: a == b, "ne": lambda a, b: a != b,
}.items():
    setattr(Arr, f"__{_name}__", _op(_fn, "bool"))


class Ptr:
    def __init__(self, buf, offset=0):
        self.buf, self.offset = buf, lift(offset)

    def __add__(self, other):
        return Ptr(self.buf, self.offset + other)

    __radd__ = __add__

    def __getitem__(self, key):
        return Ptr(self.buf, self.offset[key])


def _cells(ptr, mask, value=None):
    parts = [ptr.offset, lift(True if mask is None else mask)]
    if value is not None:
        parts.append(lift(value))
    shape = broadcast([p.shape for p in parts])
    return shape, list(zip(*(expand(p, shape) for p in parts)))


def _load(ptr, mask=None, other=0):
    shape, cells = _cells(ptr, mask)
    out = []
    for offset, on in cells:
        if on:
            assert 0 <= offset < len(ptr.buf.data), f"load at {offset} of {len(ptr.buf.data)}"
        out.append(ptr.buf.data[offset] if on else other)
    return Arr(out, shape, ptr.buf.dtype)


def _store(ptr, value, mask=None):
    for offset, on, x in _cells(ptr, mask, value)[1]:
        if on:
            assert 0 <= offset < len(ptr.buf.data), f"store at {offset} of {len(ptr.buf.data)}"
            ptr.buf.data[offset] = ROUND[ptr.buf.dtype](x)


def _reduce(fn):
    def reduce(a, axis=0):
        assert len(a.shape) == 1 and axis == 0
        return Arr([fn(a.data)], (), a.dtype)

    return reduce


def _exp(x):
    return INF if x > 89 else math.exp(x)


_PROGRAM = (0, 0, 0)

tl = types.SimpleNamespace(
    constexpr=object, tensor=object, int32="int", int64="int", float32="f32", bfloat16="bf16",
    load=_load,
    store=_store,
    program_id=lambda axis: lift(_PROGRAM[axis]),
    arange=lambda a, b: Arr(list(range(a, b)), (b - a,)),
    where=lambda c, a, b: zipped(
        lambda c_, a_, b_: a_ if c_ else b_, c, a, b, dtype=promote(lift(a), lift(b))
    ),
    full=lambda shape, value, dtype: Arr([value] * math.prod(shape), tuple(shape), dtype),
    zeros=lambda shape, dtype: Arr([ROUND[dtype](0)] * math.prod(shape), tuple(shape), dtype),
    sum=_reduce(math.fsum),
    max=_reduce(max),
    min=_reduce(min),
    exp=lambda a: zipped(_exp, a, dtype="f32"),
    maximum=lambda a, b: zipped(max, a, b),
    minimum=lambda a, b: zipped(min, a, b),
    static_range=range,
    range=range,
    debug_barrier=lambda: None,
)


class _Kernel:
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        def launch(*args, num_warps=None, **kwargs):
            global _PROGRAM
            args = [Ptr(a) if isinstance(a, Buf) else a for a in args]
            for _PROGRAM in itertools.product(*map(range, grid)):
                self.fn(*args, **kwargs)

        return launch


def jit(fn=None, **_):
    return _Kernel(fn) if fn is not None else _Kernel


triton = types.SimpleNamespace(
    jit=jit,
    cdiv=lambda a, b: -(-a // b),
    next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
)
