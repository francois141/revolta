"""The stand-in `nki.isa`: calling any `nisa.<opcode>` records that instruction with its
operands by keyword, for lowering to accept or reject; its other members (`engine`,
`reduce_cmd`, ...) are `Member`s passed by their dotted paths."""

import functools

from .. import _trace
from .._trace import NKI_ISA, NKI_LANGUAGE, KernelError, Member, Unsupported, operand
from . import constants  # noqa: F401  (the module `__getattr__` would shadow it)

# Each instruction's parameters in the order AWS's `nki.isa` reference declares them, so a
# positional operand gets its documented keyword; an instruction not listed takes keywords only.
POSITIONAL = {
    "memset": ("dst", "value", "engine"),
    "tensor_tensor": ("dst", "data1", "data2", "op", "engine"),
    "tensor_scalar": (
        "dst",
        "data",
        "op0",
        "operand0",
        "reverse0",
        "op1",
        "operand1",
        "reverse1",
        "engine",
    ),
    "activation": (
        "dst",
        "op",
        "data",
        "bias",
        "scale",
        "reduce_op",
        "reduce_res",
        "reduce_cmd",
        "engine",
    ),
    "activation_reduce": (
        "dst",
        "op",
        "data",
        "reduce_op",
        "reduce_res",
        "bias",
        "scale",
    ),
    "tensor_reduce": ("dst", "op", "data", "axis", "negate", "keepdims"),
    "tensor_copy": ("dst", "src", "engine"),
    "dma_copy": ("dst", "src", "priority", "oob_mode", "dge_mode", "engine"),
    "dma_transpose": ("dst", "src", "axes", "priority", "dge_mode", "oob_mode"),
    "nc_matmul": (
        "dst",
        "stationary",
        "moving",
        "is_stationary_onezero",
        "is_moving_onezero",
        "is_transpose",
        "accumulate",
        "tile_position",
        "tile_size",
        "perf_mode",
    ),
    "nc_transpose": ("dst", "data", "engine"),
    "iota": ("dst", "pattern", "offset", "channel_multiplier"),
    "range_select": (
        "dst",
        "on_true_tile",
        "comp_op0",
        "comp_op1",
        "bound0",
        "bound1",
        "reduce_cmd",
        "reduce_res",
        "reduce_op",
        "range_start",
        "on_false_value",
    ),
    "affine_select": (
        "dst",
        "pattern",
        "offset",
        "channel_multiplier",
        "on_true_tile",
        "on_false_value",
        "cmp_op",
    ),
    "tensor_tensor_scan": (
        "dst",
        "data0",
        "data1",
        "initial",
        "op0",
        "op1",
        "reverse0",
        "reverse1",
    ),
    "tensor_scalar_cumulative": (
        "dst",
        "src",
        "op0",
        "op1",
        "imm0",
        "imm1",
        "reduce_cmd",
    ),
    "scalar_tensor_tensor": (
        "dst",
        "data",
        "op0",
        "operand0",
        "op1",
        "operand1",
        "reverse0",
        "reverse1",
        "reduce_cmd",
        "reduce_op",
        "reduce_res",
    ),
    "tensor_scalar_reduce": (
        "dst",
        "data",
        "op0",
        "operand0",
        "reduce_op",
        "reduce_res",
        "reverse0",
        "reduce_cmd",
        "reduce_init",
        "reduce_res_negate",
    ),
    "reciprocal": ("dst", "data"),
    "tensor_copy_predicated": ("dst", "src", "predicate", "reverse_pred"),
    "select_reduce": (
        "dst",
        "predicate",
        "on_true",
        "on_false",
        "reduce_res",
        "reduce_cmd",
        "reduce_op",
        "reverse_pred",
    ),
    "nc_n_gather": ("dst", "data", "indices"),
    "tensor_partition_reduce": ("dst", "op", "data"),
    "max8": ("dst", "src"),
    "core_barrier": ("data", "cores", "engine"),
}

# Operands that name an instruction or choose how fast it runs, not what it computes.
UNMODELED = ("name",)


@functools.total_ordering
class NcVersion(Member):
    """`nisa.nc_version.gen<n>`, ordered by generation (kernels compare with `>=`, and with
    plain integers); gen3 is Trn2's NeuronCore and gen4 Trn3's."""

    def __init__(self, generation):
        super().__init__(f"{NKI_ISA}.nc_version.gen{generation}")
        self.generation = generation

    def _key(self, other):
        if isinstance(other, NcVersion):
            return other.generation
        if isinstance(other, int) and not isinstance(other, bool):
            return other
        return NotImplemented

    def __eq__(self, other):
        key = self._key(other)
        return key if key is NotImplemented else self.generation == key

    def __lt__(self, other):
        key = self._key(other)
        return key if key is NotImplemented else self.generation < key

    def __hash__(self):
        return hash(self._path)

    def __int__(self):
        return self.generation


class _NcVersions:
    def __getattr__(self, name):
        if not (name.startswith("gen") and name[3:].isdigit()):
            raise AttributeError(name)
        return NcVersion(int(name[3:]))


nc_version = _NcVersions()


def get_nc_version():
    """The NeuronCore the call is traced for, `TRACE.nc_version`."""
    return NcVersion(_trace.TRACE.nc_version)


def get_nc_sub_version():
    """The core's stepping, which no modeled instruction depends on: nki 0.8.1's default."""
    return 0


def _cleared(operands):
    """The tensor an integer multiply by 0 of its own bits clears, if `operands` are one's."""
    dst, data = operands.get("dst"), operands.get("data")
    if not isinstance(dst, _trace.Bits) or not isinstance(data, _trace.Bits):
        return None
    multiplies = operands.get("op0") == Member(f"{NKI_LANGUAGE}.multiply")
    zero = _trace.is_int(operands.get("operand0")) and operands["operand0"] == 0
    known = operands.keys() <= {"dst", "data", "op0", "operand0", "engine"}
    same = dst.view.wire() == data.view.wire()
    return dst.view if multiplies and zero and known and same else None


DOUBLE_ROW = ("double_row", Member(f"{NKI_ISA}.matmul_perf_mode.double_row"))
NO_PERF_MODE = (None, "none", Member(f"{NKI_ISA}.matmul_perf_mode.none"))


def _matmul(perf_mode=None, **operands):
    """The matmuls `nc_matmul` computes: one, or under `double_row`, whose contraction is
    split over the partitions and a first free dimension of 2, one per half, added up."""
    if perf_mode in NO_PERF_MODE:
        return [operands]
    if perf_mode not in DOUBLE_ROW:
        raise Unsupported(f"`nisa.nc_matmul`'s perf_mode {perf_mode!r}")
    halves = []
    for half in range(2):
        split = {}
        for keyword in ("stationary", "moving"):
            view = operands[keyword].pattern_view()
            if len(view.shape) < 3 or view.shape[1] != 2:
                raise KernelError(
                    f"a `double_row` matmul's `{keyword}` needs a first free dimension of 2, "
                    f"not the shape {list(view.shape)}"
                )
            split[keyword] = view.select(1, half)
        halves.append({**operands, **split})
    if operands.get("accumulate") is False:
        halves[1]["accumulate"] = True
    return halves


def _two_sources(dst, srcs, reduce_op, scales=None, **unsupported):
    """`dma_compute`'s operands, its list of sources spread over `src0` and `src1`."""
    if unsupported:
        raise Unsupported(
            f"`nisa.dma_compute`'s {', '.join(unsupported)} is not supported"
        )
    if len(srcs) != 2:
        raise Unsupported(f"`nisa.dma_compute` of {len(srcs)} sources is not supported")
    if scales is not None and any(scale != 1.0 for scale in scales):
        raise KernelError("`nisa.dma_compute`'s scales must be 1.0")
    return {"dst": dst, "src0": srcs[0], "src1": srcs[1], "reduce_op": reduce_op}


class Handle:
    """The instruction a `nisa` call returns. Its `depends_on` orders nothing: an analysis
    without the dependency sees fewer orderings than the hardware, never more."""

    def depends_on(self, *instructions, kind=None):
        if not all(isinstance(instruction, Handle) for instruction in instructions):
            raise KernelError("`depends_on` takes the instructions `nisa` calls return")


class _Opcode(Member):
    def __call__(self, *args, **kwargs):
        opcode = self.member_of(NKI_ISA)
        if "." in opcode:
            raise Unsupported(f"`{self._path}` is not supported")
        params = POSITIONAL.get(opcode, ())
        if len(args) > len(params):
            raise Unsupported(
                f"`nisa.{opcode}` takes at most {len(params)} operands by position, the rest by keyword"
            )
        operands = {}
        for keyword in UNMODELED:
            kwargs.pop(keyword, None)
        if opcode == "dma_compute":
            kwargs = _two_sources(**kwargs)
        for keyword, value in [*zip(params, args), *kwargs.items()]:
            if keyword in operands:
                raise KernelError(
                    f"operand `{keyword}` of `nisa.{opcode}` is given twice"
                )
            operands[keyword] = value
        cleared = _cleared(operands) if opcode == "tensor_scalar" else None
        if cleared is not None:
            self._emit("memset", {"dst": cleared, "value": 0.0})
            return Handle()
        for given in _matmul(**operands) if opcode == "nc_matmul" else [operands]:
            self._emit(opcode, given)
        _trace.observe(opcode, operands)
        _trace.record_observation(opcode, operands)
        return Handle()

    def _emit(self, opcode, given):
        """Records `opcode` with each operand in its wire form."""
        operands = {
            keyword: operand(keyword, value) for keyword, value in given.items()
        }
        _trace.TRACE.instruction(opcode, operands)


def register_alloc(x=0):
    return _trace.Register(x)


def register_load(dst, src):
    if not isinstance(dst, _trace.Register):
        raise KernelError("`nisa.register_load` loads into a register")
    dst.value = _trace.load_register(src)


def register_store(dst, src):
    if not isinstance(src, (_trace.Register, _trace.LoopValue)):
        raise KernelError("`nisa.register_store` stores a register")
    value = src.value if isinstance(src, _trace.Register) else src
    _Opcode(f"{NKI_ISA}.memset")(dst=dst, value=value)


def register_move(dst, src):
    if not isinstance(dst, _trace.Register):
        raise KernelError("`nisa.register_move` moves into a register")
    dst.value = src.value if isinstance(src, _trace.Register) else _trace.concrete(src)


def scalar_load(src):
    return _trace.Register(_trace.load_register(src))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _Opcode(f"{NKI_ISA}.{name}")
