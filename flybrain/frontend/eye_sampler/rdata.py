"""Minimal, safe reader for R ``save()`` files (RDX2/RDX3, XDR), for the eye map (docs/05 section 2.2).

The eye map (reiserlab/eyemap_T4, GPL-3.0) ships its tables as gzip-compressed ``.RData``. This reader
parses the R serialisation format as data only: vectors, lists, pairlists, symbols, attributes and the
compact ALTREP sequences. It never evaluates anything; closures, environments with code, bytecode and
external pointers raise ``RDataError``. Downloaded files are untrusted, so every length is bounded by
the remaining input before allocation.

Returned values: numeric, integer and logical vectors as numpy arrays (R ``NA`` integers become
``numpy`` masked values only through :func:`as_float`); character vectors as lists of ``str | None``;
lists as :class:`RList`. Attributes (``dim``, ``names``, ``dimnames``, ``class``) are kept on
:class:`RValue`.
"""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

NA_INTEGER = -(2**31)

_NILVALUE, _REF, _GLOBALENV, _UNBOUND, _MISSINGARG = 254, 255, 253, 252, 251
_BASENAMESPACE, _NAMESPACE, _PACKAGE, _PERSIST = 250, 249, 248, 247
_EMPTYENV, _BASEENV, _ALTREP = 242, 241, 238
_SYM, _LIST, _CLO, _ENV, _PROM, _LANG, _CHAR = 1, 2, 3, 4, 5, 6, 9
_LGL, _INT, _REAL, _CPLX, _STR, _DOT, _VEC, _EXPR, _RAW, _S4 = 10, 13, 14, 15, 16, 17, 19, 20, 24, 25

MAX_BYTES = 512 * 1024 * 1024


class RDataError(ValueError):
    """The file is not an R save file this reader accepts."""


@dataclass
class RValue:
    """An R object: ``value`` plus its attributes (name -> RValue or plain value)."""

    value: Any
    attrs: dict[str, Any] = field(default_factory=dict)

    def array(self) -> np.ndarray:
        """Numeric value as an array, reshaped column-major to ``dim`` when present."""
        a = np.asarray(self.value)
        d = self.attrs.get("dim")
        return a if d is None else a.reshape(tuple(int(x) for x in np.asarray(_plain(d))), order="F")


@dataclass
class RSymbol:
    name: str


@dataclass
class RList:
    items: list[Any]
    names: list[str | None] | None = None


def _plain(x: Any) -> Any:
    return x.value if isinstance(x, RValue) else x


def _named(x: Any) -> dict[str, Any]:
    """A pairlist's tagged items as {tag: item}; empty for anything else."""
    if not isinstance(x, RList) or x.names is None:
        return {}
    return {str(k): v for k, v in zip(x.names, x.items, strict=True)}


def as_float(x: Any) -> np.ndarray:
    """Numeric R vector or matrix as float64; integer and logical NA become NaN."""
    a = (x if isinstance(x, RValue) else RValue(x)).array()
    out = a.astype(np.float64)
    if a.dtype.kind == "i":
        out[a == NA_INTEGER] = np.nan
    return out


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.refs: list[Any] = []

    def _take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise RDataError("truncated R data")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def int(self) -> int:
        return struct.unpack(">i", self._take(4))[0]

    def length(self) -> int:
        n = self.int()
        if n == -1:
            hi, lo = self.int(), self.int()
            n = (hi << 32) + lo
        if n < 0 or n > len(self.data):
            raise RDataError(f"implausible length {n}")
        return n

    def string(self, n: int) -> str:
        return self._take(n).decode("utf-8", errors="replace")

    def item(self) -> Any:
        flags = self.int()
        typ = flags & 0xFF
        has_attr = bool(flags & (1 << 9))
        has_tag = bool(flags & (1 << 10))

        if typ == _NILVALUE:
            return None
        if typ in (_GLOBALENV, _UNBOUND, _MISSINGARG, _BASENAMESPACE, _EMPTYENV, _BASEENV):
            return None
        if typ == _REF:
            idx = flags >> 8
            if idx == 0:
                idx = self.int()
            if not 1 <= idx <= len(self.refs):
                raise RDataError(f"bad reference {idx}")
            return self.refs[idx - 1]
        if typ == _SYM:
            name = self.item()
            sym = RSymbol(name if isinstance(name, str) else "")
            self.refs.append(sym)
            return sym
        if typ in (_NAMESPACE, _PACKAGE, _PERSIST):
            if self.int() != 0:
                raise RDataError("unsupported persistent string")
            vals = [self.item() for _ in range(self.length())]
            self.refs.append(vals)
            return vals
        if typ == _ENV:
            # Plain data environments only: read and drop (no code is ever evaluated).
            slot: list[Any] = [None]
            self.refs.append(slot)
            self.int()  # locked
            for _ in range(4):  # enclos, frame, hashtab, attrib
                self.item()
            return slot[0]
        if typ in (_LIST, _LANG, _PROM, _DOT):
            return self._pairlist(has_attr, has_tag, typ)
        if typ == _CLO:
            raise RDataError("closures are not read")
        if typ == _CHAR:
            n = self.int()
            return None if n == -1 else self.string(n)
        if typ == _ALTREP:
            return self._altrep()

        val: Any = None  # _S4: no payload
        if typ in (_LGL, _INT, _REAL, _CPLX, _STR, _VEC, _EXPR, _RAW):
            n = self.length()
            if typ in (_LGL, _INT):
                val = np.frombuffer(self._take(4 * n), dtype=">i4").astype(np.int64)
            elif typ == _REAL:
                val = np.frombuffer(self._take(8 * n), dtype=">f8").astype(np.float64)
            elif typ == _CPLX:
                raw = np.frombuffer(self._take(16 * n), dtype=">f8").astype(np.float64)
                val = raw[0::2] + 1j * raw[1::2]
            elif typ == _STR:
                val = [self.item() for _ in range(n)]
            elif typ == _RAW:
                val = np.frombuffer(self._take(n), dtype=np.uint8).copy()
            else:
                val = RList([self.item() for _ in range(n)])
        elif typ != _S4:
            raise RDataError(f"unsupported R type {typ}")
        attrs = _named(self.item()) if has_attr else {}
        if isinstance(val, RList):
            names = attrs.get("names")
            if names is not None:
                val.names = list(_plain(names))
        return RValue(val, attrs)

    def _pairlist(self, has_attr: bool, has_tag: bool, typ: int) -> RList:
        items: list[Any] = []
        names: list[str | None] = []
        while True:
            if has_attr:
                self.item()
            tag = self.item() if has_tag else None
            items.append(self.item())
            names.append(tag.name if isinstance(tag, RSymbol) else None)
            flags = self.int()
            nxt = flags & 0xFF
            if nxt == _NILVALUE:
                break
            if nxt not in (_LIST, _LANG, _PROM, _DOT):
                # cdr is not a pairlist cell: read it as an item and stop.
                self.pos -= 4
                self.item()
                break
            has_attr = bool(flags & (1 << 9))
            has_tag = bool(flags & (1 << 10))
        return RList(items, names)

    def _altrep(self) -> Any:
        info = self.item()
        state = self.item()
        attrs = _named(self.item())
        cls = info.items[0].name if isinstance(info, RList) and isinstance(info.items[0], RSymbol) else ""
        if cls in ("compact_intseq", "compact_realseq"):
            n, start, step = (float(x) for x in np.asarray(_plain(state)))
            seq = start + step * np.arange(int(n))
            return RValue(seq.astype(np.int64) if cls == "compact_intseq" else seq, attrs)
        if cls.startswith("wrap_"):
            inner = state.items[0] if isinstance(state, RList) else _plain(state).items[0]
            if isinstance(inner, RValue):
                inner.attrs.update(attrs)
            return inner
        if cls == "deferred_string":
            arg = state.items[0] if isinstance(state, RList) else state
            vals = np.asarray(_plain(arg))
            return RValue([repr(x) if not isinstance(x, str) else x for x in vals.tolist()], attrs)
        raise RDataError(f"unsupported ALTREP class {cls!r}")


def read_rdata(path: str | Path) -> dict[str, Any]:
    """Objects of an R ``save()`` file as {name: value}."""
    with gzip.open(path, "rb") as fh:
        data = fh.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise RDataError(f"{path}: larger than {MAX_BYTES} bytes uncompressed")
    if not data.startswith((b"RDX2\n", b"RDX3\n")):
        raise RDataError(f"{path}: not an R save file")
    r = _Reader(data)
    r.pos = 5
    if r._take(2) != b"X\n":
        raise RDataError(f"{path}: only XDR format is read")
    version = r.int()
    r.int()
    r.int()
    if version == 3:
        r.string(r.int())
    elif version != 2:
        raise RDataError(f"{path}: serialisation version {version}")
    top = r.item()
    if not isinstance(top, RList) or top.names is None:
        raise RDataError(f"{path}: no named objects")
    return _named(top)
