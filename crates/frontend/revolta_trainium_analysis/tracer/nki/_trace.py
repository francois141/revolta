"""The trace one kernel call records: its tensors, its statements in program order, and
the loop iterations and `no_reorder` block each instruction is emitted in.

Every statement is a JSON-ready dict in the wire form `frontend::trace` reads. A tracer
process traces exactly one call, so the trace is this module's state."""

import ast
import math
import operator
import sys
from dataclasses import dataclass, field
from pathlib import Path

STAND_IN = Path(__file__).resolve().parent
NKI_LANGUAGE = "nki.language"
NKI_ISA = "nki.isa"
PARTITIONS_MAX = 128
PSUM_PARTITION_BYTES = 16 * 1024
ELEMENT_BYTES = {
    "float32": 4,
    "int32": 4,
    "uint32": 4,
    "bfloat16": 2,
    "float16": 2,
    "int16": 2,
    "uint16": 2,
    "float8_e4m3": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "int8": 1,
    "uint8": 1,
    "bool_": 1,
}


class Unsupported(Exception):
    """Kernel code used a part of NKI the stand-in does not model."""


class KernelError(Exception):
    """Kernel code used NKI in a way NKI rejects, e.g. a slice outside its tensor."""


@dataclass
class TileSizes:
    pmax: int = PARTITIONS_MAX
    gemm_stationary_fmax: int = 128
    gemm_moving_fmax: int = 512
    sbuf_fmax_bytes: int = 192 * 1024


@dataclass
class Program:
    """Which of the cores the kernel is launched on this trace runs."""

    id: int = 0
    count: int = 1


@dataclass
class Trace:
    tile_sizes: TileSizes = field(default_factory=TileSizes)
    nc_version: int = 3
    program: Program = field(default_factory=Program)
    names: set = field(default_factory=set)
    body: list = field(default_factory=list)
    loops: list = field(default_factory=list)
    fori_loops: list = field(default_factory=list)
    next_loop: int = 0
    no_reorder: list = field(default_factory=list)
    next_block: int = 0
    helper_calls: dict = field(default_factory=dict)
    helper_counts: dict = field(default_factory=dict)
    kernel_code: object = None
    integers: dict = field(default_factory=dict)

    def origin(self):
        return {
            "loops": [dict(loop) for loop in self.loops],
            "no_reorder": self.no_reorder[0] if self.no_reorder else None,
        }

    def unique(self, base):
        name, version = base, 0
        while name in self.names:
            version += 1
            name = f"{base}~{version}"
        self.names.add(name)
        return name

    def instruction(self, opcode, operands):
        self.body.append(
            {
                "instruction": {
                    "opcode": opcode,
                    "operands": operands,
                    "origin": self.origin(),
                }
            }
        )


TRACE = Trace()


def reset(tile_sizes, nc_version, program):
    global TRACE
    TRACE = Trace(tile_sizes=tile_sizes, nc_version=nc_version, program=program)
    return TRACE


# =============================================================================
# Values
# =============================================================================


class Member:
    """A member of `nki.language` or `nki.isa` the stand-in gives no meaning of its own,
    e.g. `nl.add` or `nisa.engine.vector`, passed to an instruction by its dotted path."""

    def __init__(self, path):
        self._path = path

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Member(f"{self._path}.{name}")

    def __call__(self, *args, **kwargs):
        raise Unsupported(f"`{self._path}` is not supported")

    def __eq__(self, other):
        if isinstance(other, DtypeOf):
            return other == self
        if isinstance(other, str):
            return self.member_of(NKI_LANGUAGE) == other
        return isinstance(other, Member) and other._path == self._path

    def __hash__(self):
        """A `nki.language` member hashes as its bare name: NKI's dtypes are those strings."""
        return hash(str(self))

    def __or__(self, other):
        """`nl.DType | None` in an annotation, which CPython evaluates."""
        return Member(f"{self._path} | {other!r}")

    def __ror__(self, other):
        return Member(f"{other!r} | {self._path}")

    def __repr__(self):
        return self._path

    def __str__(self):
        """A `nki.language` member's bare name, as kernels compare dtypes by `str`."""
        name = self.member_of(NKI_LANGUAGE)
        return self._path if name is None else name

    def member_of(self, module):
        prefix = module + "."
        return self._path[len(prefix) :] if self._path.startswith(prefix) else None


class DtypeOf:
    """`t.dtype` of a tensor whose dtype the call may not give."""

    def __init__(self, tensor):
        self.tensor = tensor

    def name(self):
        return self.tensor.dtype_name

    def __eq__(self, other):
        if isinstance(other, DtypeOf) and other.tensor is self.tensor:
            return True
        if other is None:
            return False
        mine = self.name()
        theirs = dtype_name(other)
        if mine is None or theirs is None:
            raise Unsupported(
                f"comparing `{self.tensor.name}.dtype` needs the call to give its dtype"
            )
        return mine == theirs

    def __hash__(self):
        name = self.name()
        return hash(self.tensor.name if name is None else name)

    def __repr__(self):
        return f"{self.tensor.name}.dtype"

    def __str__(self):
        if self.name() is None:
            raise Unsupported(f"`str({self!r})` needs the call to give its dtype")
        return self.name()


def dtype_name(value):
    if isinstance(value, str):
        return value
    if isinstance(value, DtypeOf):
        return value.name()
    if isinstance(value, Member):
        return value.member_of(NKI_LANGUAGE)
    return None


def wire_dtype(value):
    if isinstance(value, DtypeOf):
        return {"of": value.tensor.name}
    if isinstance(value, Member) and value.member_of(NKI_LANGUAGE) is not None:
        return {"named": value.member_of(NKI_LANGUAGE)}
    if isinstance(value, str) and value in ELEMENT_BYTES:
        return {"named": value}
    raise KernelError(
        f"a dtype must be a tensor's `dtype` or an `nl` type, not `{value!r}`"
    )


def _strides(shape):
    strides, step = [], 1
    for extent in reversed(shape):
        strides.append(step)
        step *= extent
    return list(reversed(strides))


class Views:
    """NKI's view methods (`nki.language.NkiTensor`): each returns a `Pattern` sharing the
    tensor's storage, an element offset and `[step, count]` pairs over its row-major
    layout, as the docs define them. On-chip, dimension 0 is the partitions and stays put."""

    def pattern_view(self):
        raise NotImplementedError

    def _on_chip(self):
        return self.pattern_view().tensor.place != "hbm"

    def _with(self, pairs, offset):
        view = self.pattern_view()
        return Pattern(view.tensor, [list(pair) for pair in pairs], offset)

    def _dim(self, dim, what):
        rank = len(self.pattern_view().pattern)
        dim = non_negative(dim, f"{what}'s dimension")
        if dim >= rank:
            raise KernelError(f"{what}'s dimension {dim} is outside a view of {rank}")
        if dim == 0 and self._on_chip():
            raise KernelError(
                f"{what} may not change an on-chip tile's partition dimension"
            )
        return dim

    def get_pattern(self):
        return [list(pair) for pair in self.pattern_view().pattern]

    @property
    def strides(self):
        return tuple(step for step, _ in self.pattern_view().pattern)

    @property
    def offset(self):
        return self.pattern_view().offset

    @property
    def size(self):
        return math.prod(count for _, count in self.pattern_view().pattern)

    @property
    def ndim(self):
        return len(self.pattern_view().pattern)

    @property
    def buffer(self):
        return Member(f"{NKI_LANGUAGE}.{self.pattern_view().tensor.place}")

    def is_contiguous(self):
        pairs = self.pattern_view().pattern
        free = pairs[1:] if self._on_chip() else pairs
        expected = 1
        for step, count in reversed(free):
            if count != 1 and step != expected:
                return False
            expected *= count
        return True

    def covers_tensor(self):
        """Whether the view holds every element of its tensor, in the tensor's own order."""
        size = math.prod(self.pattern_view().tensor.shape)
        return self.offset == 0 and self.size == size and self.is_contiguous()

    def slice(self, dim, start, end, step=1):
        view = self.pattern_view()
        rank = len(view.pattern)
        dim = non_negative(dim, "`slice`'s dimension")
        if dim >= rank:
            raise KernelError(f"`slice`'s dimension {dim} is outside a view of {rank}")
        stride, count = view.pattern[dim]
        start, end = (
            non_negative(start, "`slice`'s start"),
            non_negative(end, "`slice`'s end"),
        )
        step = non_negative(step, "`slice`'s step")
        if not (start < end <= count and step >= 1):
            raise KernelError(
                f"`slice({dim}, {start}, {end}, {step})` of extent {count}"
            )
        pairs = view.pattern[:]
        pairs[dim] = [stride * step, -(-(end - start) // step)]
        return self._with(pairs, view.offset + start * stride)

    def select(self, dim, index):
        view = self.pattern_view()
        if not is_int(index):
            raise Unsupported("`select` of a runtime index is not supported")
        dim = self._dim(dim, "`select`")
        stride, count = view.pattern[dim]
        index = non_negative(index, "`select`'s index")
        if index >= count:
            raise KernelError(f"`select({dim}, {index})` of extent {count}")
        pairs = view.pattern[:dim] + view.pattern[dim + 1 :]
        return self._with(pairs, view.offset + index * stride)

    def reshape_dim(self, dim, shape):
        view = self.pattern_view()
        dim = non_negative(dim, "`reshape_dim`'s dimension")
        stride, count = view.pattern[dim]
        shape = _infer(list(shape), count, "`reshape_dim`")
        if dim == 0 and self._on_chip() and len(shape) != 1:
            raise KernelError(
                "`reshape_dim` may not split an on-chip tile's partitions"
            )
        inner = _strides(shape)
        split = [[stride * step, extent] for step, extent in zip(inner, shape)]
        return self._with(
            view.pattern[:dim] + split + view.pattern[dim + 1 :], view.offset
        )

    def reshape(self, *shape, **keyword):
        view = self.pattern_view()
        if "shape" in keyword:
            shape = (keyword.pop("shape"),)
        if keyword:
            raise KernelError(f"`reshape` takes no {', '.join(keyword)}")
        shape = (
            list(shape[0])
            if len(shape) == 1 and isinstance(shape[0], (tuple, list))
            else list(shape)
        )
        shape = _infer(shape, self.size, "`reshape`")
        if not self.is_contiguous():
            raise Unsupported("`reshape` of a non-contiguous view is not supported")
        if self._on_chip():
            partition_step, partitions = view.pattern[0]
            if shape[0] != partitions:
                raise KernelError(
                    "`reshape` of an on-chip tile must keep its partitions"
                )
            pairs = [[partition_step, partitions]]
            pairs += [
                [step, extent] for step, extent in zip(_strides(shape[1:]), shape[1:])
            ]
        else:
            pairs = [[step, extent] for step, extent in zip(_strides(shape), shape)]
        return self._with(pairs, view.offset)

    def permute(self, *dims, **keyword):
        view = self.pattern_view()
        if "dims" in keyword:
            dims = (keyword.pop("dims"),)
        if keyword:
            raise KernelError(f"`permute` takes no {', '.join(keyword)}")
        dims = (
            list(dims[0])
            if len(dims) == 1 and isinstance(dims[0], (tuple, list))
            else list(dims)
        )
        if sorted(dims) != list(range(len(view.pattern))):
            raise KernelError(
                f"`permute({dims})` is not a permutation of a view of {len(view.pattern)}"
            )
        if self._on_chip() and dims[0] != 0:
            raise KernelError("`permute` must keep an on-chip tile's partitions first")
        return self._with([view.pattern[d] for d in dims], view.offset)

    def flatten_dims(self, start_dim, end_dim):
        view = self.pattern_view()
        if start_dim == 0 and self._on_chip():
            raise KernelError(
                "`flatten_dims` may not merge an on-chip tile's partitions"
            )
        merged = view.pattern[start_dim : end_dim + 1]
        # A dimension of count 1 is contiguous with any other, whatever its step.
        merged = [pair for pair in merged if pair[1] != 1] or merged[-1:]
        for (step, _), (inner_step, inner_count) in zip(merged, merged[1:]):
            if step != inner_step * inner_count:
                raise KernelError(
                    "`flatten_dims` merges only dimensions contiguous in memory"
                )
        pair = [merged[-1][0], math.prod(count for _, count in merged)]
        return self._with(
            view.pattern[:start_dim] + [pair] + view.pattern[end_dim + 1 :], view.offset
        )

    def squeeze_dim(self, dim):
        view = self.pattern_view()
        dim = self._dim(dim, "`squeeze_dim`")
        if view.pattern[dim][1] != 1:
            raise KernelError(f"`squeeze_dim({dim})` of extent {view.pattern[dim][1]}")
        return self._with(view.pattern[:dim] + view.pattern[dim + 1 :], view.offset)

    def expand_dim(self, dim):
        view = self.pattern_view()
        dim = non_negative(dim, "`expand_dim`'s dimension")
        if dim == 0 and self._on_chip():
            raise KernelError(
                "`expand_dim` may not insert before an on-chip tile's partitions"
            )
        return self._with(
            view.pattern[:dim] + [[1, 1]] + view.pattern[dim:], view.offset
        )

    def broadcast(self, dim, size):
        view = self.pattern_view()
        dim = self._dim(dim, "`broadcast`")
        if view.pattern[dim][1] != 1:
            raise KernelError(
                f"`broadcast({dim}, {size})` of extent {view.pattern[dim][1]}"
            )
        pairs = view.pattern[:]
        pairs[dim] = [0, non_negative(size, "`broadcast`'s size")]
        return self._with(pairs, view.offset)

    def view(self, dtype):
        view = self.pattern_view()
        if view.tensor.dtype == dtype:
            return view
        size = ELEMENT_BYTES.get(view.tensor.dtype_name)
        if size is not None and size == ELEMENT_BYTES.get(dtype_name(dtype)):
            return Bits(view)
        raise Unsupported(
            "reinterpreting a tensor's bits as another dtype is not modelled"
        )

    reinterpret_cast = view

    def rearrange(self, *args, **kwargs):
        raise Unsupported("`rearrange` is not supported")

    def vector_select(self, dim, vector_offset):
        if dim != 0:
            raise KernelError("`vector_select` selects dimension 0 only")
        view = self.pattern_view()
        pattern = [[0, vector_offset.shape[0]], *view.pattern[1:]]
        return _dynamic(view, pattern, view.offset, {"vector_offset": vector_offset})


def _infer(shape, total, what):
    if shape.count(-1) > 1:
        raise KernelError(f"{what} infers at most one extent")
    known = math.prod(extent for extent in shape if extent != -1)
    if -1 in shape:
        if known == 0 or total % known:
            raise KernelError(f"{what} cannot infer an extent of {shape} from {total}")
        shape[shape.index(-1)] = total // known
    shape = [non_negative(extent, f"an extent of {what}") for extent in shape]
    if math.prod(shape) != total:
        raise KernelError(f"{what} to {shape} changes the element count {total}")
    return shape


class Tensor(Views):
    """A tensor: a kernel argument or an HBM tensor (`place` "hbm"), or an on-chip tile
    ("sbuf", "psum"). Its shape is concrete, as `@nki.jit` specializes it per call."""

    def __init__(self, name, shape, place, dtype, known_dtype=None):
        self.name = name
        self.shape = tuple(shape)
        self.place = place
        self.dtype_name = known_dtype if known_dtype is not None else dtype_name(dtype)

    @property
    def dtype(self):
        return DtypeOf(self)

    def pattern_view(self):
        return Pattern(
            self,
            [[step, extent] for step, extent in zip(_strides(self.shape), self.shape)],
            0,
        )

    def __getitem__(self, key):
        keys = expand(key, len(self.shape))
        if _stepped(keys):
            return self.pattern_view()[keys]
        return Region(self, subscript(keys)).checked()

    def ap(self, pattern, offset=0, dtype=None, **indices):
        if dtype is not None and self.dtype != dtype:
            raise Unsupported(f"`{self.name}.ap`'s `dtype` is not supported")
        if any(indices.get(name) is not None for name in ROW_BASES):
            return _dynamic(self.pattern_view(), pattern, offset or 0, indices)
        given = [name for name, value in indices.items() if value is not None]
        if any(name not in ("indirect_dim", *ROW_BASES) for name in given):
            raise Unsupported(f"`{self.name}.ap`'s {', '.join(given)} is not supported")
        pairs = []
        for pair in pattern:
            step, count = pair
            pairs.append([integer(step, "a step"), non_negative(count, "a count")])
        return Pattern(self, pairs, non_negative(offset or 0, "an offset"))

    def indirect(self, index, num_elem=None):
        if not isinstance(index, Tensor):
            raise KernelError(f"`{self.name}.indirect` takes an index tile")
        count = None if num_elem is None else non_negative(num_elem, "num_elem")
        return Indirect(self, index, count)

    def __iter__(self):
        raise Unsupported(f"iterating over tensor `{self.name}` is not supported")

    def __repr__(self):
        return self.name

    def wire(self):
        return {"tensor": self.name}


def expand(key, rank):
    """`key` as a tuple with its one `...` replaced by whole slices of the dimensions it spans."""
    keys = key if isinstance(key, tuple) else (key,)
    if keys.count(Ellipsis) > 1:
        raise KernelError("a subscript may hold at most one `...`")
    if Ellipsis in keys:
        at = keys.index(Ellipsis)
        whole = (slice(None),) * (rank - len(keys) + 1)
        keys = keys[:at] + whole + keys[at + 1 :]
    return keys


def _stepped(keys):
    """Whether a subscript has a slice with a step, which only a view can take."""
    return any(isinstance(item, slice) and item.step not in (None, 1) for item in keys)


def subscript(key):
    keys = key if isinstance(key, tuple) else (key,)
    dims = []
    for item in keys:
        if isinstance(item, slice):
            if item.step not in (None, 1):
                raise Unsupported("a tensor slice with a step is not supported")
            bounds = [
                None if bound is None else non_negative(bound, "a slice bound")
                for bound in (item.start, item.stop)
            ]
            dims.append({"slice": bounds})
        elif is_int(item):
            dims.append({"index": non_negative(item, "an index")})
        else:
            raise Unsupported(
                f"a tensor index must be an integer or a slice, not `{item!r}`"
            )
    return dims


def resolve(dims, extents):
    """`dims` against `extents`, numpy's rule: trailing dimensions omitted are whole."""
    if len(dims) > len(extents):
        raise KernelError(
            f"{len(dims)} indices into a tensor of {len(extents)} dimensions"
        )
    dims = dims + [{"slice": [None, None]}] * (len(extents) - len(dims))
    selected = []
    for dimension, (dim, extent) in enumerate(zip(dims, extents)):
        if "index" in dim:
            if dim["index"] >= extent:
                raise KernelError(
                    f"index {dim['index']} of dimension {dimension} is outside {extent}"
                )
            selected.append(("index", dim["index"]))
        else:
            start, stop = dim["slice"]
            start = 0 if start is None else start
            stop = extent if stop is None else stop
            if not start < stop <= extent:
                raise KernelError(
                    f"slice {start}:{stop} of dimension {dimension} is empty or outside {extent}"
                )
            selected.append(("slice", start, stop - start))
    return selected


class Region(Views):
    """A rectangular region of a tensor, its subscript as written."""

    def __init__(self, tensor, dims):
        self.tensor = tensor
        self.dims = dims

    def checked(self):
        self.selected = resolve(self.dims, self.tensor.shape)
        return self

    @property
    def shape(self):
        return tuple(sel[2] for sel in self.selected if sel[0] == "slice")

    @property
    def dtype(self):
        return self.tensor.dtype

    def __getitem__(self, key):
        """A region of this region: the two compose to one rectangle of the tensor."""
        kept = [i for i, sel in enumerate(self.selected) if sel[0] == "slice"]
        if _stepped(expand(key, len(kept))):
            return self.pattern_view()[key]
        inner = resolve(
            subscript(expand(key, len(kept))), [self.selected[i][2] for i in kept]
        )
        dims = []
        for sel in self.selected:
            dims.append({"index": sel[1]} if sel[0] == "index" else None)
        for position, sel in zip(kept, inner):
            start = self.selected[position][1]
            if sel[0] == "index":
                dims[position] = {"index": start + sel[1]}
            else:
                dims[position] = {"slice": [start + sel[1], start + sel[1] + sel[2]]}
        return Region(self.tensor, dims).checked()

    def pattern_view(self):
        steps = _strides(self.tensor.shape)
        offset = sum(step * sel[1] for step, sel in zip(steps, self.selected))
        pairs = [
            [step, sel[2]]
            for step, sel in zip(steps, self.selected)
            if sel[0] == "slice"
        ]
        return Pattern(self.tensor, pairs, offset)

    def ap(self, pattern, offset=None, **unsupported):
        return self.pattern_view().ap(pattern, offset, **unsupported)

    def wire(self):
        return {"region": {"tensor": self.tensor.name, "dims": self.dims}}


class Pattern(Views):
    """A view of `tensor`: element `local` at `offset + sum(step * local)` of its row-major
    layout, one `[step, count]` pair per dimension."""

    def __init__(self, tensor, pattern, offset):
        self.tensor = tensor
        self.pattern = pattern
        self._offset = offset

    def pattern_view(self):
        return self

    @property
    def offset(self):
        return self._offset

    def ap(self, pattern, offset=None, **indices):
        base = self._offset + (offset or 0)
        if any(indices.get(name) is not None for name in ROW_BASES):
            return _dynamic(self, pattern, base, indices)
        return self.tensor.ap(pattern, base, **indices)

    def __getitem__(self, key):
        view = self
        dim = 0
        for item in expand(key, len(self.pattern)):
            if isinstance(item, slice):
                count = view.pattern[dim][1]
                start, stop, step = item.indices(count)
                if (
                    item.start is not None
                    and item.start < 0
                    or item.stop is not None
                    and item.stop < 0
                ):
                    raise Unsupported("a negative slice bound is not supported")
                view = view.slice(dim, start, stop, step)
                dim += 1
            elif is_int(item):
                view = view._select_any(dim, item)
            else:
                raise Unsupported(
                    f"a view index must be an integer or a slice, not `{item!r}`"
                )
        return view

    def _select_any(self, dim, index):
        stride, count = self.pattern[dim]
        index = non_negative(index, "an index")
        if index >= count:
            raise KernelError(f"index {index} of dimension {dim} is outside {count}")
        return Pattern(
            self.tensor,
            self.pattern[:dim] + self.pattern[dim + 1 :],
            self._offset + index * stride,
        )

    @property
    def shape(self):
        return tuple(count for _, count in self.pattern)

    @property
    def dtype(self):
        return self.tensor.dtype

    def wire(self):
        return {
            "pattern": {
                "tensor": self.tensor.name,
                "pattern": self.pattern,
                "offset": self._offset,
            }
        }


class Bits:
    """A view's elements reinterpreted as a dtype of their size: no operand but of the
    integer multiply by 0 that clears them, whatever they held."""

    def __init__(self, view):
        self.view = view


ROW_BASES = {"vector_offset": "per_partition", "scalar_offset": "shared"}


def _dynamic(view, pattern, offset, indices):
    """`view.ap` with a run-time index scaled by the step of `view`'s `indirect_dim`."""
    dim = indices.pop("indirect_dim", 0)
    (name, index), *more = [
        (name, value) for name, value in indices.items() if value is not None
    ]
    if more:
        raise Unsupported(f"`ap` with both `{name}` and `{more[0][0]}`")
    if isinstance(index, Register) and isinstance(index.value, LoopValue):
        if name != "scalar_offset":
            raise Unsupported(f"`ap`'s `{name}` must be a tile, not a register")
        return _scalar_offset(view, pattern, offset, dim, index.value, within=False)
    if isinstance(index, Register) and name == "scalar_offset":
        stride, _ = view.pattern_view().pattern[dim]
        start = non_negative(offset + index.value * stride, "a register's offset")
        return view.pattern_view().tensor.ap(pattern, start)
    if name == "scalar_offset" and (is_int(index) or isinstance(index, LoopValue)):
        return _scalar_offset(view, pattern, offset, dim, index)
    if not isinstance(index, Views):
        raise Unsupported(f"`ap`'s `{name}` must be a tile, not `{index!r}`")
    if name == "vector_offset" and dim != 0:
        raise KernelError("`vector_offset` supports `indirect_dim=0` only")
    pairs = [
        [non_negative(step, "a step"), non_negative(count, "a count")]
        for step, count in pattern
    ]
    stride, extent = view.pattern_view().pattern[dim]
    return Dynamic(
        view.pattern_view().tensor,
        pairs,
        offset,
        ROW_BASES[name],
        index,
        stride,
        extent,
    )


class LoopValue:
    """An integer the trace knows only per iteration of the enclosing `nl.fori_loop`s: a
    function of their iteration values and of the registers their bodies load, combined
    with integers by + - * // %, as the scalar engine computes it."""

    def __init__(self, loop_id=None, of=None, deps=None):
        self.of = (lambda env: env[loop_id]) if of is None else of
        self.deps = frozenset([loop_id]) if deps is None else deps

    def _binary(self, other, op):
        if isinstance(other, Register):
            other = other.value
        if not (is_int(other) or isinstance(other, LoopValue)):
            return NotImplemented
        return combine(self, other, op)

    def _reflected(self, other, op):
        return self._binary(other, lambda a, b: op(b, a))

    def __add__(self, other):
        return self._binary(other, operator.add)

    def __radd__(self, other):
        return self._reflected(other, operator.add)

    def __sub__(self, other):
        return self._binary(other, operator.sub)

    def __rsub__(self, other):
        return self._reflected(other, operator.sub)

    def __mul__(self, other):
        return self._binary(other, operator.mul)

    def __rmul__(self, other):
        return self._reflected(other, operator.mul)

    def __floordiv__(self, other):
        return self._binary(other, operator.floordiv)

    def __rfloordiv__(self, other):
        return self._reflected(other, operator.floordiv)

    def __mod__(self, other):
        return self._binary(other, operator.mod)

    def __rmod__(self, other):
        return self._reflected(other, operator.mod)

    def at(self, env):
        if not self.deps <= env.keys():
            raise Unsupported(
                f"`{self!r}` is used outside the `nl.fori_loop` it varies in"
            )
        return self.of(env)

    def __index__(self):
        raise Unsupported("a `nl.fori_loop` iteration value used as a Python integer")

    def __bool__(self):
        raise Unsupported("a `nl.fori_loop` iteration value used as a Python condition")

    def _compared(self, other):
        raise Unsupported("a `nl.fori_loop` iteration value compared in Python")

    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _compared
    __hash__ = None

    def __repr__(self):
        return "fori_loop value"


def combine(lhs, rhs, op):
    """`op` of two integers or loop values, as a loop value."""

    def value(item, env):
        return item.at(env) if isinstance(item, LoopValue) else int(item)

    deps = frozenset().union(
        *(item.deps for item in (lhs, rhs) if isinstance(item, LoopValue))
    )
    return LoopValue(of=lambda env: op(value(lhs, env), value(rhs, env)), deps=deps)


def _scalar_offset(view, pattern, offset, dim, index, within=True):
    """`view.ap` moved by `index`, a compile-time or loop iteration value, along `dim`:
    within the extent of `dim`, or, for a register, anywhere from the tensor's start."""
    pairs = [
        [non_negative(step, "a step"), non_negative(count, "a count")]
        for step, count in pattern
    ]
    base = view.pattern_view()
    stride, extent = base.pattern[dim]
    moved = LoopPattern(base.tensor, pairs, offset, stride, extent, index, within)
    return moved if isinstance(index, LoopValue) else moved.resolved({})


class LoopPattern:
    """A view whose start moves with `nl.fori_loop` iteration values: its wire form is
    replaced by each iteration's static pattern when the loop runs its body."""

    def __init__(self, tensor, pattern, offset, stride, extent, index, within=True):
        self.tensor = tensor
        self.pattern = pattern
        self.offset = offset
        self.stride = stride
        self.extent = extent
        self.index = index
        self.within = within

    @property
    def shape(self):
        return tuple(count for _, count in self.pattern)

    @property
    def dtype(self):
        return self.tensor.dtype

    def resolved(self, env):
        row = (
            self.index.at(env) if isinstance(self.index, LoopValue) else int(self.index)
        )
        if not self.within:
            start = non_negative(self.offset + row * self.stride, "a register's offset")
            return self.tensor.ap(self.pattern, start)
        if not 0 <= row < self.extent:
            raise KernelError(
                f"`scalar_offset` {row} of `{self.tensor.name}` is outside its extent {self.extent}"
            )
        return Pattern(self.tensor, self.pattern, self.offset + row * self.stride)

    def wire(self):
        return {"loop_pattern": self}


def record_observation(opcode, operands):
    """Keeps what `observe` needs to update the integers tiles hold at each iteration of
    the enclosing `nl.fori_loop`s, whose bodies are traced once."""
    if TRACE.fori_loops:
        TRACE.body[-1]["observe"] = (opcode, dict(operands))


def run_loop(loop):
    """The statements a `nl.fori_loop` outside any other runs: the declarations of the
    bodies it nests once, first, then each iteration's instructions, with the views and
    values that vary by iteration resolved and the registers its bodies load bound."""
    declarations, instructions = [], []
    _declarations(loop, declarations)
    _run(loop, {}, {}, instructions)
    return declarations + instructions


def _declarations(loop, found):
    for statement in loop["body"]:
        if "fori" in statement:
            _declarations(statement["fori"], found)
        elif "instruction" not in statement:
            found.append(statement)


def _run(loop, env, indices, emitted):
    lower, upper = (
        bound.at(env) if isinstance(bound, LoopValue) else bound
        for bound in (loop["lower"], loop["upper"])
    )
    loop_id = loop["loop"]["loop_id"]
    for index, value in enumerate(range(lower, upper, loop["step"])):
        env[loop_id], indices[loop_id] = value, index
        for statement in loop["body"]:
            if "fori" in statement:
                _run(statement["fori"], env, indices, emitted)
            elif "instruction" in statement:
                emitted.append(_run_instruction(statement, env, indices))


def _run_instruction(statement, env, indices):
    if "load" in statement:
        _bind(*statement["load"], env)
    instruction = _at_iteration(statement["instruction"], env, indices)
    if "observe" in statement:
        opcode, operands = statement["observe"]
        observe(opcode, {key: _resolved(value, env) for key, value in operands.items()})
    return {"instruction": instruction}


def _resolved(value, env):
    if isinstance(value, (LoopPattern, LoopValue)):
        return value.resolved(env) if isinstance(value, LoopPattern) else value.at(env)
    return value


def _bind(src, value, env):
    """Binds the register a body traced once took to vary to the integer a `register_load`
    of `src` reads at this iteration, or checks the integer the trace took it to hold."""
    values = integers(_resolved(src, env))
    known = values[0] if values is not None and len(values) == 1 else None
    if isinstance(value, LoopValue):
        if known is None:
            raise Unsupported(
                "a register loaded from an element whose integer the trace does not know"
            )
        (key,) = value.deps
        env[key] = known
    elif known is not None and known != value:
        raise Unsupported(
            "a register a `nl.fori_loop` body loads holds a different integer at a later iteration"
        )


def _at_iteration(wire, env, indices):
    if isinstance(wire, dict):
        moved = wire.get("loop_pattern")
        if isinstance(moved, LoopPattern):
            return moved.resolved(env).wire()
        held = wire.get("loop_value")
        if isinstance(held, LoopValue):
            return operand("value", held.at(env))
        if wire.get("loop_id") in indices and "kind" in wire:
            return dict(wire, index=indices[wire["loop_id"]])
        return {key: _at_iteration(item, env, indices) for key, item in wire.items()}
    if isinstance(wire, list):
        return [_at_iteration(item, env, indices) for item in wire]
    return wire


class Dynamic:
    """A view whose start run-time indices move: an operand of a DMA, of no other use."""

    def __init__(self, tensor, pattern, offset, base, index, stride, extent):
        self.tensor = tensor
        self.pattern = pattern
        self.offset = offset
        self.base = base
        self.index = index
        self.stride = stride
        self.extent = extent

    @property
    def shape(self):
        return tuple(count for _, count in self.pattern)

    @property
    def dtype(self):
        return self.tensor.dtype

    def wire(self):
        return {
            "dynamic": {
                "tensor": self.tensor.name,
                "pattern": self.pattern,
                "offset": self.offset,
                "index": self.index.wire(),
                "base": self.base,
                "stride": self.stride,
                "extent": self.extent,
            }
        }


class Indirect:
    def __init__(self, tensor, index, count):
        self.tensor = tensor
        self.index = index
        self.count = count

    def wire(self):
        return {
            "indirect": {
                "tensor": self.tensor.name,
                "index": self.index.name,
                "count": self.count,
            }
        }


class Broadcast:
    def __init__(self, tensor, shape):
        self.tensor = tensor
        self.shape = shape

    def wire(self):
        return {"broadcast": {"tensor": self.tensor.name, "shape": list(self.shape)}}


def is_int(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return (
        type(value).__module__ == "numpy"
        and hasattr(value, "dtype")
        and value.dtype.kind in "iu"
    )


def integer(value, what):
    value = concrete(value) if isinstance(value, Register) else value
    if not is_int(value):
        raise KernelError(f"{what} must be an integer, not `{value!r}`")
    return int(value)


def non_negative(value, what):
    value = integer(value, what)
    if value < 0:
        raise Unsupported(f"{what} must not be negative, not {value}")
    return value


def operand(keyword, value):
    """The wire form of instruction operand `keyword`."""
    if isinstance(
        value, (Tensor, Region, Pattern, Dynamic, LoopPattern, Indirect, Broadcast)
    ):
        return value.wire()
    if isinstance(value, Member):
        return {"member": value._path}
    if isinstance(value, LoopValue):
        return {"loop_value": value}
    if isinstance(value, DtypeOf):
        name = value.name()
        if name is None:
            raise Unsupported(f"operand `{keyword}` needs the call to give `{value!r}`")
        return {"member": f"{NKI_LANGUAGE}.{name}"}
    if value is None:
        return {"none": None}
    if isinstance(value, bool):
        return {"bool": value}
    if is_int(value):
        return {"int": int(value)} if value >= 0 else {"scalar": float(value)}
    if isinstance(value, float) or (
        type(value).__module__ == "numpy" and hasattr(value, "dtype")
    ):
        value = float(value)
        if math.isnan(value):
            raise Unsupported(f"operand `{keyword}` is NaN")
        if math.isinf(value):
            return {"infinity": "negative" if value < 0 else "positive"}
        return {"scalar": value}
    if (
        isinstance(value, (tuple, list))
        and value
        and all(isinstance(item, (tuple, list)) and len(item) == 2 for item in value)
    ):
        what = f"a pair of operand `{keyword}`"
        for step, count in value:
            if not is_int(step):
                raise KernelError(f"{what} must hold integers, not `{step!r}`")
        return {
            "pairs": [[int(step), non_negative(count, what)] for step, count in value]
        }
    if isinstance(value, (tuple, list)):
        return {
            "ints": [
                non_negative(item, f"an item of operand `{keyword}`") for item in value
            ]
        }
    raise Unsupported(
        f"operand `{keyword}` of type `{type(value).__name__}` is not supported"
    )


# =============================================================================
# Registers and the integers tiles hold
# =============================================================================

INTEGER_DTYPES = {"int32", "uint32", "int16", "uint16", "int8", "uint8"}


class Register:
    """A scalar register: the integer the trace takes it to hold, which every
    `register_load` it comes from records for lowering to check against the run."""

    def __init__(self, value=0):
        self.value = value if isinstance(value, LoopValue) else concrete(value)

    def _binary(self, other, op):
        if not (is_int(other) or isinstance(other, Register)):
            return NotImplemented
        lhs, rhs = self.value, other.value if isinstance(other, Register) else other
        if isinstance(lhs, LoopValue) or isinstance(rhs, LoopValue):
            return Register(combine(lhs, rhs, op))
        return Register(op(lhs, int(rhs)))

    def __add__(self, other):
        return self._binary(other, lambda a, b: a + b)

    def __radd__(self, other):
        return self._binary(other, lambda a, b: b + a)

    def __sub__(self, other):
        return self._binary(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return self._binary(other, lambda a, b: b - a)

    def __mul__(self, other):
        return self._binary(other, lambda a, b: a * b)

    def __rmul__(self, other):
        return self._binary(other, lambda a, b: b * a)

    def __floordiv__(self, other):
        return self._binary(other, lambda a, b: a // b)

    def __mod__(self, other):
        return self._binary(other, lambda a, b: a % b)

    def __lshift__(self, other):
        return self._binary(other, lambda a, b: a << b)

    def __rshift__(self, other):
        return self._binary(other, lambda a, b: a >> b)

    def __and__(self, other):
        return self._binary(other, lambda a, b: a & b)

    def __or__(self, other):
        return self._binary(other, lambda a, b: a | b)

    def __bool__(self):
        raise Unsupported("branching on a register's run-time value is not supported")

    def __repr__(self):
        return f"register({self.value})"


def concrete(value):
    """The integer `value` is, a register standing for the one it holds."""
    if isinstance(value, Register) and isinstance(value.value, LoopValue):
        raise Unsupported(
            "a register a `nl.fori_loop` body loads is used where the trace needs its integer"
        )
    if isinstance(value, Register):
        return value.value
    if not is_int(value):
        raise KernelError(f"a register holds an integer, not `{value!r}`")
    return int(value)


def _flat_elements(view):
    """`view`'s tensor and the row-major element offsets the view covers, in its order."""
    view = view.pattern_view()
    offsets = [view.offset]
    for step, count in view.pattern:
        offsets = [base + step * i for base in offsets for i in range(count)]
    return view.tensor, offsets


def _tracked(tensor):
    return tensor.dtype_name in INTEGER_DTYPES


def set_contents(tensor, contents):
    if contents is not None:
        TRACE.integers[tensor.name] = dict(enumerate(contents))


def integers(view):
    """The integers `view` holds, if the trace knows every one."""
    if not isinstance(view, (Tensor, Region, Pattern)):
        return None
    tensor, offsets = _flat_elements(view)
    known = TRACE.integers.get(tensor.name, {})
    if not all(offset in known for offset in offsets):
        return None
    return [known[offset] for offset in offsets]


def _assign(view, values):
    tensor, offsets = _flat_elements(view)
    known = TRACE.integers.setdefault(tensor.name, {})
    for at, offset in enumerate(offsets):
        known.pop(offset, None)
        if values is not None and _tracked(tensor):
            known[offset] = values[at % len(values)]


INTEGER_OPS = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    "maximum": max,
    "minimum": min,
    "right_shift": lambda a, b: a >> b,
    "left_shift": lambda a, b: a << b,
    "bitwise_and": lambda a, b: a & b,
    "bitwise_or": lambda a, b: a | b,
}


def _integer(value):
    if is_int(value):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _apply(op, lhs, rhs, reverse=False):
    name = op.member_of(NKI_LANGUAGE) if isinstance(op, Member) else None
    function = INTEGER_OPS.get(name)
    if function is None or lhs is None or rhs is None:
        return None
    if reverse:
        lhs, rhs = rhs, lhs
    if name.endswith("shift") and any(b < 0 for b in rhs):
        return None
    return [function(a, b) for a, b in zip(lhs, rhs)]


def _scalar_step(values, op, operand, reverse):
    scalar = _integer(operand)
    if values is None or scalar is None:
        return None
    return _apply(op, values, [scalar] * len(values), reverse is True)


def _results(opcode, operands):
    if opcode in ("dma_copy", "tensor_copy"):
        return integers(operands.get("src"))
    if opcode == "memset":
        value = _integer(operands.get("value"))
        return None if value is None else [value]
    if opcode == "tensor_tensor":
        lhs, rhs = integers(operands.get("data1")), integers(operands.get("data2"))
        return _apply(operands.get("op"), lhs, rhs)
    if opcode == "tensor_scalar":
        values = integers(operands.get("data"))
        values = _scalar_step(
            values,
            operands.get("op0"),
            operands.get("operand0"),
            operands.get("reverse0"),
        )
        if operands.get("op1") is not None:
            values = _scalar_step(
                values,
                operands.get("op1"),
                operands.get("operand1"),
                operands.get("reverse1"),
            )
        return values
    return None


def observe(opcode, operands):
    """Update the integers the trace knows tiles to hold after `opcode` writes `dst`."""
    dst = operands.get("dst")
    if not isinstance(dst, (Tensor, Region, Pattern)):
        return
    values = _results(opcode, operands)
    if values is not None and len(values) not in (1, len(_flat_elements(dst)[1])):
        values = None
    _assign(dst, values)


def load_register(src):
    """The integer a `register_load` of `src` reads, recorded for lowering to check."""
    values = integers(src)
    known = values is not None and len(values) == 1
    if not known and not TRACE.fori_loops:
        raise Unsupported(
            "a register loaded from an element whose integer the trace does not know"
        )
    value = values[0] if known else LoopValue(("register", len(TRACE.body)))
    TRACE.instruction(
        "register_load", {"src": src.wire(), "value": operand("value", value)}
    )
    if TRACE.fori_loops:
        TRACE.body[-1]["load"] = (src, value)
    return value


# =============================================================================
# Naming
# =============================================================================

_MODULE_TREES = {}


def _tree(filename):
    if filename not in _MODULE_TREES:
        try:
            _MODULE_TREES[filename] = ast.parse(Path(filename).read_text())
        except (OSError, SyntaxError):
            _MODULE_TREES[filename] = None
    return _MODULE_TREES[filename]


def _target(frame):
    """The name the statement running in `frame` binds its current call's value to: `x`
    for `x = call(...)` and `obj.x = call(...)`."""
    positions = list(frame.f_code.co_positions())
    index = frame.f_lasti // 2
    if index >= len(positions):
        return None
    lineno, end_lineno, col, end_col = positions[index]
    tree = _tree(frame.f_code.co_filename)
    if tree is None or lineno is None:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            value = node.value
            span = (
                value.lineno,
                value.end_lineno,
                value.col_offset,
                value.end_col_offset,
            )
            if span == (lineno, end_lineno, col, end_col):
                target = (
                    node.targets[0] if isinstance(node, ast.Assign) else node.target
                )
                if isinstance(target, ast.Name):
                    return target.id
                if isinstance(target, ast.Attribute):
                    return target.attr
    return None


def caller_frame():
    frame = sys._getframe(1)
    while frame is not None and Path(frame.f_code.co_filename).resolve().is_relative_to(
        STAND_IN
    ):
        frame = frame.f_back
    return frame


def tensor_name(name=None):
    """A unique name for the tensor the kernel is declaring: `name=` if given, else its
    assignment target; prefixed by each helper call it is declared in, outermost first, and
    suffixed by each enclosing NKI loop's index."""
    frame = caller_frame()
    base = name or (_target(frame) if frame is not None else None) or "t"
    prefixes = []
    while frame is not None and frame.f_code is not TRACE.kernel_code:
        code = frame.f_code
        if frame not in TRACE.helper_calls:
            count = TRACE.helper_counts.get(code.co_qualname, 0)
            TRACE.helper_counts[code.co_qualname] = count + 1
            TRACE.helper_calls[frame] = count
        prefixes.append(f"{code.co_qualname}[{TRACE.helper_calls[frame]}].")
        frame = frame.f_back
    suffix = "".join(f".{loop['index']}" for loop in TRACE.loops)
    return TRACE.unique("".join(reversed(prefixes)) + base + suffix)


# =============================================================================
# Declarations
# =============================================================================


def extents(shape, what):
    if not isinstance(shape, (tuple, list)) or not shape:
        raise KernelError(f"{what}'s shape must be a non-empty tuple, not `{shape!r}`")
    result = []
    for extent in shape:
        extent = non_negative(extent, f"an extent of {what}")
        if extent == 0:
            raise KernelError(f"{what}'s extents must be positive")
        result.append(extent)
    return result


def declare_hbm(shape, dtype, name=None, shared=True, constant=None):
    """An HBM tensor; every core sees one `shared` tensor, told apart by its `name`.
    A `constant` (its elements, row-major) gives the tensor its contents."""
    shape = extents(shape, "an HBM tensor")
    tensor = Tensor(tensor_name(name), shape, "hbm", dtype)
    declaration = {
        "name": tensor.name,
        "shape": shape,
        "dtype": wire_dtype(dtype),
        "sharing": {"shared": name or ""} if shared else {"private": None},
    }
    if constant is not None:
        declaration["constant"] = constant
    TRACE.body.append({"declare_hbm": declaration})
    return tensor


def declare_tile(shape, dtype, buffer, address=None, name=None):
    shape = extents(shape, "a tile")
    if len(shape) < 2:
        raise KernelError("a tile's shape must be `(partitions, free, ...)`")
    if not 1 <= shape[0] <= PARTITIONS_MAX:
        raise KernelError(
            f"a tile spans 1 to {PARTITIONS_MAX} partitions, not {shape[0]}"
        )
    placed = None if address is None else place(address, shape, dtype, buffer)
    tensor = Tensor(tensor_name(name), shape, buffer, dtype)
    TRACE.body.append(
        {
            "declare": {
                "name": tensor.name,
                "shape": shape,
                "dtype": wire_dtype(dtype),
                "buffer": buffer,
                "address": placed,
                "renewed_by": TRACE.fori_loops[-1] if TRACE.fori_loops else None,
            }
        }
    )
    return tensor


def place(address, shape, dtype, buffer):
    if not isinstance(address, tuple) or len(address) != 2:
        raise KernelError(
            f"`address=` must be a `(partition, offset)` tuple, not `{address!r}`"
        )
    partition = non_negative(address[0], "a partition offset")
    offset = non_negative(address[1], "a byte offset")
    name = dtype_name(dtype)
    if name is None:
        raise Unsupported(
            f"a tile placed by `address=` needs the call to give `{dtype!r}`"
        )
    if name not in ELEMENT_BYTES:
        raise Unsupported(
            f"a tile placed by `address=` of dtype `{name}` is not supported"
        )
    element_bytes = ELEMENT_BYTES[name]
    free = math.prod(shape[1:])
    capacity = (
        TRACE.tile_sizes.sbuf_fmax_bytes if buffer == "sbuf" else PSUM_PARTITION_BYTES
    )
    if (
        partition + shape[0] > PARTITIONS_MAX
        or offset + free * element_bytes > capacity
    ):
        raise KernelError(
            f"a tile of {shape[0]} partitions of {free} {element_bytes}-byte elements at "
            f"({partition}, {offset}) does not fit in `nl.{buffer}`"
        )
    return {"partition": partition, "offset": offset, "element_bytes": element_bytes}
