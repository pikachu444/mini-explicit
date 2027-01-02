# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase C infrastructure tests: layering, Warp-free pre-check, resources, and commercial units."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import replace
from graphlib import TopologicalSorter
import importlib.util
import inspect
from itertools import islice, product
import os
from pathlib import Path
import re
import subprocess
import sys
from textwrap import dedent
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np
import pytest

from miniexp import (
    ElasticMaterial,
    EnergyHistory,
    JohnsonCookFailure,
    JohnsonCookMaterial,
    Model,
    OutputRequest,
    Part,
    Property,
    SolidProperty,
    Solver,
    SolverConfig,
    estimate_model_memory,
    plan_execution,
)
from miniexp.elements import get_element_handler
from miniexp.model import Material
from miniexp.io.rad import load_rad
from miniexp.io.rad.starter import STARTER_PARSERS
from miniexp.io.units import resolve_unit_scale
from miniexp.resources import DeviceMemoryInfo, HostMemoryInfo, is_consumer_fp64_gpu

REPO_ROOT = Path(__file__).resolve().parent.parent


def _imports_in_file(path: Path, *, runtime_only: bool = False) -> List[str]:
    """Resolve both 'from .lawX import f' and 'from . import lawX'."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
    return _imports_in_tree(tree, package, runtime_only=runtime_only)


def _imports_in_tree(tree: ast.Module, package: str, *, runtime_only: bool) -> List[str]:
    if runtime_only:
        refs = _References(tree)
        symbols, writes = refs.symbols, refs.writes
        setters = refs.aliases({"setattr"}, direct=True)
        flags, modules = set(), set()
        modified_modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "typing":
                flags.update(symbols[a] for a in node.names if a.name == "TYPE_CHECKING")
            if isinstance(node, ast.Import):
                modules.update(symbols[a] for a in node.names if a.name == "typing")
            if (isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING"
                    and not isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Name)):
                modified_modules.add(symbols[node.value])
            if (isinstance(node, ast.Call) and len(node.args) == 3
                    and any(refs.key(fn) in setters for fn in refs.direct_targets(node.func))
                    and isinstance(node.args[0], ast.Name)
                    and _string_value(node.args[1], refs.strings) == "TYPE_CHECKING"):
                modified_modules.add(symbols[node.args[0]])
        # All aliases share typing's module dictionary. A write can also precede
        # a from-import, so neither spelling proves the branch is unreachable.
        if modified_modules and modified_modules & refs.aliases(modules, direct=True):
            modules.clear()
            flags.clear()
        # Only an unambiguous import proves that the guarded branch cannot execute.
        flags = {key for key in flags if len(writes[key]) == 1}
        modules = {key for key in modules if len(writes[key]) == 1}
        for node in ast.walk(tree):
            if not isinstance(node, ast.If):
                continue
            test = node.test
            if ((isinstance(test, ast.Name) and symbols[test] in flags)
                    or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
                        and isinstance(test.value, ast.Name) and symbols[test.value] in modules)):
                node.body.clear()  # The else branch is still a runtime dependency.
    return [module for _, module in _import_edges(tree, package)]


def _import_name(call: ast.Call, refs: _References) -> str | None:
    target = call.args[0] if call.args else next(
        (kw.value for kw in call.keywords if kw.arg == "name"), None
    )
    return _string_value(target, refs.strings)


def _import_edges(tree: ast.Module, package: str) -> Iterator[tuple[ast.AST, str]]:
    """Keep the import site for checks that depend on where a dependency is loaded."""
    refs = _References(tree)
    loaders = refs.aliases({"import_module", "__import__"}, direct=True)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield node, f"{module}.{alias.name}"
        elif isinstance(node, ast.Call) and any(
            refs.key(target) in loaders for target in refs.direct_targets(node.func)
        ):
            # Internal edges must be explicit, including lazy imports inside functions.
            module = _import_name(node, refs)
            assert module and module.split(".")[0] not in {"", "miniexp"}, (
                f"{package}:{node.lineno} dynamic import {ast.unparse(node)}"
            )
            yield node, module


def _subclasses(base: type) -> set[type]:
    """Concrete coupling is forbidden even when the class is private."""
    classes = set()
    for cls in base.__subclasses__():
        classes.add(cls)
        classes.update(_subclasses(cls))
    return classes


def _public_subclasses(base: type) -> set[type]:
    """Registry coverage only applies to public classes, including indirect descendants."""
    return {cls for cls in _subclasses(base) if not cls.__name__.startswith("_")}


def _without_docstrings(path: Path) -> ast.Module:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                del node.body[0]
    return tree


def _referenced_name(node: ast.AST, constants: dict[ast.Name, str] | None = None) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.alias):
        return node.name.rsplit(".", 1)[-1]
    if isinstance(node, ast.Call) and _referenced_name(node.func) == "getattr" and len(node.args) >= 2:
        return _string_value(node.args[1], constants or {})
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"get", "__getitem__"} and node.args):
        return _string_value(node.args[0], constants or {})
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        return _string_value(node.slice, constants or {})
    return None


def _string_values(
    node: ast.expr | None, strings: dict[ast.Name, str],
    refs: _References | None = None, seen: frozenset[_Symbol] = frozenset(),
) -> Iterator[str]:
    """Fold literal expressions, optionally checking every possible loop binding."""
    def parts(expr: ast.expr) -> Iterator[str]:
        return _string_values(expr, strings, refs, seen)

    def integers(expr: ast.expr) -> Iterator[int]:
        # Resolve only literal integer bindings, and only in formatting positions.
        for origin in refs.origins(expr, seen) if refs is not None else (expr,):
            if isinstance(origin, ast.Constant) and type(origin.value) is int:
                yield origin.value

    def decimal(expr: ast.expr, spec: str | None) -> Iterator[str]:
        # Restrict widths and fields before formatting. Never evaluate a
        # template's attribute lookups or allocate an arbitrary padding.
        if spec is not None and re.fullmatch(r"0?[0-9]{0,2}d?", spec):
            for number in integers(expr):
                yield format(number, spec)

    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, ast.Name):
        if node in strings:
            yield strings[node]
        elif refs is not None and (key := refs.symbols[node]) not in seen:
            for value in refs.writes.get(key, ()):
                yield from _string_values(value, strings, refs, seen | {key})
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        for left, right in product(parts(node.left), parts(node.right)):
            yield left + right
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        for template in parts(node.left):
            value = node.right
            # A trailing card ID may be dynamic. Fold only the keyword.
            if (refs is not None and isinstance(value, ast.Tuple) and len(value.elts) == 2
                    and re.search(r"/%0?[0-9]{0,2}[diu]$", template)):
                template = template.rsplit("/", 1)[0]
                value = value.elts[0]
            if re.fullmatch(r"[^%]*%0?[0-9]{0,2}[diu][^%]*", template):
                for number in integers(value):
                    yield template % number
            elif re.fullmatch(r"[^%]*%s[^%]*", template):
                for literal in parts(value):
                    yield template.replace("%s", literal)
    elif isinstance(node, ast.JoinedStr):
        for combination in product(*(parts(part) for part in node.values)):
            yield "".join(combination)
        if (refs is not None and len(node.values) >= 2 and isinstance(node.values[-1], ast.FormattedValue)
                and isinstance(node.values[-2], ast.Constant) and node.values[-2].value.endswith("/")):
            yield from parts(ast.JoinedStr(values=node.values[:-1]))
    elif isinstance(node, ast.FormattedValue):
        spec = "" if node.format_spec is None else _string_value(node.format_spec, strings)
        if node.conversion == -1 or (not spec and node.conversion in (ord("s"), ord("r"), ord("a"))):
            yield from decimal(node.value, spec)
        if spec == "" and node.conversion in (-1, ord("s")):
            yield from parts(node.value)
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
          and node.func.attr == "format" and 2 <= len(node.args) <= 64 and not node.keywords):
        # Fold plain positional fields only. Do not execute a format string,
        # resolve arbitrary attributes, or expand dynamic argument sequences.
        # Bound both the alternatives per binding and the Cartesian product.
        candidates = [tuple(islice(parts(arg), 64)) for arg in node.args]
        for template in islice(parts(node.func.value), 64):
            if len(template) > 4096:
                continue
            chunks = re.split(r"\{([0-9]{0,2})\}", template)
            fields = chunks[1::2]
            if not 2 <= len(fields) <= 64 or any("{" in s or "}" in s for s in chunks[::2]):
                continue
            if all(fields):
                indices = [int(field) for field in fields]
            elif not any(fields):
                indices = list(range(len(fields)))
            else:
                continue
            if max(indices) >= len(candidates):
                continue
            for values in islice(product(*candidates), 64):
                if len(template) + sum(len(values[i]) for i in indices) <= 4096:
                    yield "".join(s + values[i] for s, i in zip(chunks[:-1:2], indices, strict=True)) + chunks[-1]
    elif isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        if isinstance(node.func, ast.Name) and refs is not None and refs.key(node.func) == "str":
            yield from decimal(node.args[0], "")
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "join":
            # Fold literal sequences only. Never iterate a user expression or
            # expand a long separator into an unbounded intermediate string.
            items = node.args[0]
            if isinstance(items, ast.Name) and refs is not None:
                key = refs.symbols[items]
                bindings = refs.writes.get(key, ())
                # A second use could mutate or expose a list before this join.
                if len(bindings) == 1 and refs.read_counts[key] == 1:
                    items = bindings[0]
            if not isinstance(items, (ast.List, ast.Tuple)) or len(items.elts) > 64:
                return
            sep = _string_value(node.func.value, strings)
            if sep is None:
                return
            values = []
            for item in items.elts:
                literal = _string_value(item, strings)
                if literal is None:
                    return
                values.append(literal)
            if sum(map(len, values)) + max(0, len(values) - 1) * len(sep) <= 4096:
                yield sep.join(values)
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "format":
            for template in parts(node.func.value):
                field = re.fullmatch(r"([^{}]*)\{0?(?:!s)?(?::([^{}]*))?\}([^{}]*)", template)
                if field:
                    prefix, spec, suffix = field.groups()
                    for value in decimal(node.args[0], spec or ""):
                        yield prefix + value + suffix
                    # One literal field only. Never execute a template or
                    # follow its attribute/index lookups and padding directives.
                    if spec in (None, "", "s"):
                        for literal in parts(node.args[0]):
                            yield prefix + literal + suffix


def _string_value(node: ast.expr | None, strings: dict[ast.Name, str]) -> str | None:
    # Dynamic imports and Warp options require one unambiguous value.
    return next(_string_values(node, strings), None)


@pytest.mark.host
@pytest.mark.parametrize("source", [
    'sep.join(["a", "b"])', '"".join(["a", value])', '"".join(make_parts())',
    '"".join(["a", *tail])', '"".join(["a", 1])', '"".join(["a"] * 1000)',
    pytest.param(f'{"x"*4096!r}.join(["a", "b"])', id="oversized-separator"),
])
def test_dynamic_or_oversized_join_is_not_folded(source: str) -> None:
    assert _string_value(ast.parse(source, mode="eval").body, {}) is None


_Symbol = str | tuple[ast.AST, str]


def _lexical_bindings(tree: ast.Module) -> tuple[
    dict[ast.AST, _Symbol], dict[_Symbol, list[ast.expr | None]],
    list[tuple[ast.Subscript, ast.expr]],
]:
    """Associate each load with writes in the nearest binding scope, including closure captures."""
    symbols: dict[ast.AST, _Symbol] = {}
    writes: dict[_Symbol, list[ast.expr | None]] = defaultdict(list)
    reads: dict[ast.Name, tuple[ast.AST, ...]] = {}
    values: dict[ast.Name, ast.expr] = {}

    loops: list[tuple[ast.expr, ast.expr]] = []
    unpacking: list[tuple[ast.expr, ast.expr]] = []
    indexed: list[tuple[ast.Subscript, ast.expr]] = []
    positions: dict[ast.Name, int] = {}

    def visit(node: ast.AST, parents: tuple[ast.AST, ...]) -> None:
        scope = parents[-1]

        def bind(name: str, target: ast.AST, value: ast.expr | None = None) -> None:
            symbols[target] = scope, name
            writes[scope, name].append(value)

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            if not isinstance(node, ast.Lambda):
                bind(node.name, node)
            # Methods capture enclosing functions, never the class namespace.
            inner = (*(p for p in parents if not isinstance(p, ast.ClassDef)), node)
            # Decorators and defaults are evaluated in the defining scope.
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.arguments):
                    for arg in ast.iter_child_nodes(child):
                        visit(arg, inner if isinstance(arg, ast.arg) else parents)
                else:
                    body = child is node.body if isinstance(node, ast.Lambda) else isinstance(child, ast.stmt)
                    visit(child, inner if body else parents)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # Only the first iterator is evaluated outside the comprehension.
            # As with methods, the comprehension body cannot capture class attributes.
            inner = (*(p for p in parents if not isinstance(p, ast.ClassDef)), node)
            for generator in node.generators:
                loops.append((generator.target, generator.iter))
            for child in ast.iter_child_nodes(node):
                if child is node.generators[0]:
                    for part in ast.iter_child_nodes(child):
                        visit(part, parents if part is child.iter else inner)
                else:
                    visit(child, inner)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            loops.append((node.target, node.iter))
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name):
                    values[target] = node.value
                elif isinstance(target, (ast.Tuple, ast.List)):
                    unpacking.append((target, node.value))
                elif isinstance(target, ast.Subscript):
                    indexed.append((target, node.value))
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                reads[node] = parents
            else:
                positions[node] = len(writes[scope, node.id])
                bind(node.id, node, values.get(node))
        elif isinstance(node, ast.arg):
            bind(node.arg, node)
        elif isinstance(node, ast.alias):
            bind(node.asname or node.name.split(".")[0], node)
        elif isinstance(node, ast.MatchAs) and node.name:
            bind(node.name, node)
        for child in ast.iter_child_nodes(node):
            visit(child, parents)

    visit(tree, (tree,))
    for node, parents in reads.items():
        symbols[node] = next(
            ((p, node.id) for p in reversed(parents) if (p, node.id) in writes), node.id
        )

    def sequences(source: ast.expr, seen: frozenset[ast.expr] = frozenset()) -> Iterator[ast.List | ast.Tuple]:
        if source in seen:
            return
        seen = seen | {source}
        if isinstance(source, (ast.List, ast.Tuple)):
            yield source
        elif isinstance(source, ast.Name):
            for choice in tuple(writes.get(symbols[source], ())):
                if choice is not None:
                    yield from sequences(choice, seen)
        elif (isinstance(source, ast.Subscript) and isinstance(source.slice, ast.Constant)
              and type(source.slice.value) is int):
            i = source.slice.value
            for base in sequences(source.value, seen):
                if 0 <= i < len(base.elts):
                    yield from sequences(base.elts[i], seen)

    # Retain a possible indexed update at its exact position, including
    # conditional writes. Other members keep their original provenance.
    updates = []
    for target, value in indexed:
        if (isinstance(target.value, ast.Name) and isinstance(target.slice, ast.Constant)
                and type(target.slice.value) is int):
            i = target.slice.value
            for base in sequences(target.value):
                if isinstance(base, ast.List) and 0 <= i < len(base.elts):
                    items = [*base.elts[:i], value, *base.elts[i + 1:]]
                    updates.append((symbols[target.value], ast.List(elts=items, ctx=ast.Load())))
    for key, value in updates:
        writes[key].append(value)

    def bindings(target: ast.expr, source: ast.expr) -> Iterator[tuple[ast.Name, ast.expr]]:
        # Resolve the container after all lexical scopes and rebindings
        # are known. Keep a name as-is when binding a single member.
        if isinstance(target, ast.Name):
            yield target, source
            return
        if not isinstance(target, (ast.Tuple, ast.List)):
            return
        if not isinstance(source, (ast.Tuple, ast.List)):
            for choice in sequences(source):
                yield from bindings(target, choice)
            return
        targets, items = target.elts, source.elts
        for i, left in enumerate(targets):
            if isinstance(left, ast.Starred):
                # A star receives a list, leaving any suffix aligned to the end.
                end = len(items) - (len(targets) - i - 1)
                if end < i:
                    return
                targets = [*targets[:i], left.value, *targets[i + 1:]]
                items = [*items[:i], ast.List(elts=items[i:end], ctx=ast.Load()), *items[end:]]
                break
        if len(targets) == len(items):
            for left, right in zip(targets, items, strict=True):
                yield from bindings(left, right)

    def loop_items(source: ast.expr, seen: frozenset[_Symbol] = frozenset()) -> Iterator[ast.expr]:
        if isinstance(source, ast.Name):
            key = symbols[source]
            found = False
            if key not in seen:
                for choice in tuple(writes.get(key, ())):
                    if choice is not None:
                        for item in loop_items(choice, seen | {key}):
                            found = True
                            yield item
            if not found:
                yield source  # Preserve ID provenance even for an opaque iterable.
        elif isinstance(source, (ast.List, ast.Tuple, ast.Set)):
            yield from source.elts
        elif isinstance(source, ast.Call) and source.args and isinstance(source.func, ast.Name):
            wrapper = symbols[source.func]
            if wrapper == "iter" and len(source.args) == 1:
                yield from loop_items(source.args[0], seen)
            elif wrapper == "enumerate":
                for item in loop_items(source.args[0], seen):
                    yield ast.Tuple(elts=[ast.Constant(None), item], ctx=ast.Load())

    def record(target: ast.expr, source: ast.expr) -> None:
        # Replace the original store in place before adding alternatives.
        # A synthetic second write would obscure a unique loop constant.
        for name, value in bindings(target, source):
            bound = writes[symbols[name]]
            if name in positions:
                bound[positions.pop(name)] = value
            else:
                bound.append(value)

    for target, source in unpacking:
        record(target, source)
    for target, iterable in loops:
        for item in loop_items(iterable):
            record(target, item)
    return symbols, writes, indexed


class _References:
    """Share lexical identity and member lookup across the import, dispatch and Warp checks."""

    def __init__(self, tree: ast.Module) -> None:
        self.symbols, self.writes, indexed = _lexical_bindings(tree)
        self.read_counts = Counter(key for node, key in self.symbols.items()
                                   if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load))
        self.imports = {
            key: _referenced_name(node) for node, key in self.symbols.items() if isinstance(node, ast.alias)
        }
        self.assignments = [
            (key, value) for key, values in self.writes.items() for value in values if value is not None
        ]
        self.strings: dict[ast.Name, str] = {}
        # A first assignment is not proof of the runtime value after a rebind.
        while True:
            before = len(self.strings)
            for node, key in self.symbols.items():
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    values = self.writes.get(key, [])
                    if len(values) == 1 and (literal := _string_value(values[0], self.strings)) is not None:
                        self.strings[node] = literal
            if len(self.strings) == before:
                break
        self.captures = {
            self.symbols[pattern]: field
            for node in ast.walk(tree) if isinstance(node, ast.MatchClass)
            for field, pattern in zip(node.kwd_attrs, node.kwd_patterns, strict=True)
            if isinstance(pattern, ast.MatchAs) and pattern.name
        }
        self.getters: set[_Symbol] = {"getattr"}
        self._index_mappings(tree, indexed)
        self.getters = self.aliases(self.getters, direct=True)

    def _index_mappings(self, tree: ast.Module, indexed: list[tuple[ast.Subscript, ast.expr]]) -> None:
        # Resolve the owner of dict before mapping copies are indexed. An
        # unrelated module or a parameter can use the same member name.
        constructors: set[_Symbol] = {"dict"}
        modules: set[_Symbol] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(self.symbols[a] for a in node.names if a.name == "builtins")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "builtins":
                constructors.update(self.symbols[a] for a in node.names if a.name == "dict")

        def builtin_dict(func: ast.expr) -> bool:
            for target in self.direct_targets(func):
                for source in self.origins(target):
                    if isinstance(source, ast.Name) and self.symbols[source] in constructors:
                        return True
                    for obj, name in self.members(source):
                        if name == "dict" and any(
                            isinstance(owner, ast.Name) and self.symbols[owner] in modules
                            for owner in self.origins(obj)
                        ):
                            return True
            return False

        # Index by the dictionary expression itself so writes via an alias
        # are visible through every name for that table, without crossing scopes.
        self.entries: dict[ast.expr, list[tuple[ast.expr | None, ast.expr]]] = {
            node: list(zip(node.keys, node.values, strict=True))
            for node in ast.walk(tree) if isinstance(node, ast.Dict)
        }
        updates = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                # Both the constructor and a bound update method may be
                # called through aliases, including a chain of assignments.
                for func in self.origins(node.func):
                    if builtin_dict(func):
                        self.entries[node] = list(self._dictionary_items(node))
                    elif isinstance(func, ast.Attribute) and func.attr == "update":
                        updates.append((func.value, node))
        for target, value in indexed:
            for table in self.origins(target.value):
                if table in self.entries:
                    self.entries[table].append((target.slice, value))
        for receiver, update in updates:
            for table in self.origins(receiver):
                if table in self.entries:
                    self.entries[table].extend(self._dictionary_items(update))
        # Resolve positional mappings and ** expansions after indexing all
        # writes. Visit each literal table at most once per destination.
        self.entries = {
            table: list(self._mapping_entries(table, set())) if any(k is None for k, _ in items) else items
            for table, items in self.entries.items()
        }

    def origins(self, expr: ast.expr, seen: frozenset[_Symbol] = frozenset()) -> Iterator[ast.expr]:
        """Follow bound methods and other direct aliases without following cycles."""
        if isinstance(expr, ast.Name):
            key = self.symbols[expr]
            if key in seen:
                return
            # Imports and unbound names such as the builtin dict are terminal origins.
            if key not in self.writes or key in self.imports:
                yield expr
            for value in self.writes.get(key, ()):
                if value is not None:
                    yield from self.origins(value, seen | {key})
        else:
            yield expr

    def tables(self, func: ast.expr) -> Iterator[ast.expr]:
        for method in self.origins(func):
            if isinstance(method, ast.Attribute) and method.attr in {"get", "__getitem__"}:
                yield method.value

    @staticmethod
    def _dictionary_items(call: ast.Call) -> Iterator[tuple[ast.expr | None, ast.expr]]:
        """Both dict() and update() accept a positional mapping and named entries."""
        for arg in call.args:
            yield None, arg
        for kw in call.keywords:
            yield ast.Constant(kw.arg) if kw.arg is not None else None, kw.value

    def _mapping_entries(
        self, table: ast.expr, seen: set[ast.expr],
    ) -> Iterator[tuple[ast.expr, ast.expr]]:
        if table in seen:
            return
        seen.add(table)
        for key, value in self.entries.get(table, ()):
            if key is not None:
                yield key, value
            else:
                for source in self.origins(value):
                    yield from self._mapping_entries(source, seen)

    def members(self, node: ast.AST) -> Iterator[tuple[ast.expr, str]]:
        if isinstance(node, ast.Attribute):
            yield node.value, node.attr
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            if (name := _string_value(node.slice, self.strings)) is not None:
                yield node.value, name
        elif isinstance(node, ast.Call) and node.args:
            if len(node.args) >= 2 and self.key(node.func) in self.getters:
                if (name := _string_value(node.args[1], self.strings)) is not None:
                    yield node.args[0], name
            elif (name := _string_value(node.args[0], self.strings)) is not None:
                for table in self.tables(node.func):
                    yield table, name

    def key(self, node: ast.AST) -> _Symbol | None:
        if isinstance(node, ast.Name):
            return self.symbols[node]
        return next((name for _, name in self.members(node)), None)

    def direct_targets(self, expr: ast.expr, seen: frozenset[ast.expr] = frozenset()) -> Iterator[ast.expr]:
        """Follow literal container lookups, conservatively retaining all choices for opaque indices."""
        if expr in seen:
            return
        yield expr
        if isinstance(expr, ast.Subscript):
            containers = (expr.value,)
            index = expr.slice
        elif isinstance(expr, ast.Call) and expr.args:
            containers = tuple(self.tables(expr.func))
            index = expr.args[0]
            if containers and len(expr.args) > 1:
                yield from self.direct_targets(expr.args[1], seen | {expr})
        else:
            return
        for container in containers:
            for base in self.origins(container):
                for table in self.direct_targets(base, seen | {expr}):
                    yield from self._selected_targets(table, index, seen | {expr})

    def _selected_targets(
        self, table: ast.expr, index: ast.expr, seen: frozenset[ast.expr],
    ) -> Iterator[ast.expr]:
        if isinstance(table, (ast.List, ast.Tuple)):
            choices = table.elts
            if isinstance(index, ast.Constant) and type(index.value) is int:
                choices = choices[index.value:index.value + 1]
        elif table in self.entries:
            key = _string_value(index, self.strings)
            choices = [value for k, value in self.entries[table]
                       if key is None or _string_value(k, self.strings) in (None, key)]
        else:
            return
        for value in choices:
            yield from self.direct_targets(value, seen)

    def aliases(self, names: set[_Symbol], *, strings: bool = False, direct: bool = False) -> set[_Symbol]:
        """Propagate aliases by binding, so unrelated functions may reuse local names."""
        aliases = names.copy()
        aliases.update(key for key, name in self.imports.items() if name in names)
        aliases.update(key for key, name in self.captures.items() if name in names)
        bindings = []
        for key, value in self.assignments:
            if strings and _has_string(value):
                aliases.add(key)
            refs = self.direct_targets(value) if direct else ast.walk(value)
            bindings.append((key, {self.key(ref) for ref in refs}))
        while True:
            before = len(aliases)
            for key, refs in bindings:
                if refs & aliases:
                    aliases.add(key)
            if len(aliases) == before:
                return aliases

    def references(self, node: ast.AST, names: set[_Symbol]) -> bool:
        return any(self.key(n) in names for n in ast.walk(node))


def _has_string(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Constant) and isinstance(n.value, str) for n in ast.walk(node))


def _check_class_dispatch(tree: ast.Module, names: set[str], path: Path) -> None:
    refs = _References(tree)
    checks = refs.aliases({"isinstance"})
    classes = refs.aliases(names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and refs.key(node.func) in checks and len(node.args) == 2:
            assert not refs.references(node.args[1], classes), f"{path}:{node.lineno} {ast.unparse(node)}"


def _check_id_dispatch(tree: ast.Module, path: Path) -> None:
    fields = {"law_type", "fail_type", "failure_type", "prop_type"}
    refs = _References(tree)
    strings = refs.strings

    def identifiers(names: set[str]) -> set[_Symbol]:
        # A local named law_type is still an ID even when its producer is opaque.
        keys: set[_Symbol] = set(names)
        keys.update(key for key in refs.writes if isinstance(key, tuple) and key[1] in names)
        return refs.aliases(keys)

    ids = identifiers(fields)
    property_ids = identifiers({"prop_type"})
    literals = refs.aliases(set(), strings=True)
    comparisons = refs.aliases({"eq", "ne"}, direct=True)

    def references_id(node: ast.AST, names: set[_Symbol] = ids) -> bool:
        return refs.references(node, names)

    def string_keys(table: ast.expr, *, update: bool = False) -> bool:
        # The indexed entries include positional update(src) copies and
        # keyword keys such as dict(none=cb), which have no string AST node.
        if any(_has_string(k) or refs.references(k, literals)
               for k, _ in refs.entries.get(table, ()) if k is not None):
            return True
        if isinstance(table, ast.Call) and (update or table in refs.entries):
            args = [*table.args, *(kw.value for kw in table.keywords if kw.arg is None)]
            return any(kw.arg is not None for kw in table.keywords) or any(
                _has_string(arg) or refs.references(arg, literals) for arg in args
            )
        return False

    keyed = {name for name, value in refs.assignments if string_keys(value)}
    for node in ast.walk(tree):
        name = None
        if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store)
                and (_has_string(node.slice) or _string_value(node.slice, strings) is not None)):
            name = refs.key(node.value)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "update" and string_keys(node, update=True)):
            name = refs.key(node.func.value)
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.BitOr) and string_keys(node.value):
            name = refs.key(node.target)
        if name:
            keyed.add(name)
    # Mutating a direct alias also mutates its source table.
    while True:
        sources = {refs.symbols[value] for name, value in refs.assignments
                   if name in keyed and isinstance(value, ast.Name)}
        if sources <= keyed:
            break
        keyed.update(sources)
    maps = refs.aliases(keyed)

    def dispatch(table: ast.expr, key: ast.expr) -> bool:
        return references_id(key, property_ids) or (
            (string_keys(table) or refs.references(table, maps)) and references_id(key)
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and dispatch(node.value, node.slice):
            raise AssertionError(f"{path}:{node.lineno} {ast.unparse(node)}")
        if isinstance(node, ast.Call):
            if node.args and any(dispatch(table, node.args[0]) for table in refs.tables(node.func)):
                raise AssertionError(f"{path}:{node.lineno} {ast.unparse(node)}")
            if refs.key(node.func) in refs.getters and len(node.args) >= 2:
                key = node.args[1]
                if references_id(key) or _string_value(key, strings) in fields:
                    raise AssertionError(f"{path}:{node.lineno} {ast.unparse(node)}")
            for origin in refs.origins(node.func):
                for method in refs.direct_targets(origin):
                    if (isinstance(method, ast.Attribute)
                            and method.attr in {"startswith", "endswith", "find", "rfind"}
                            and (references_id(method.value) or references_id(node))):
                        raise AssertionError(f"{path}:{node.lineno} {ast.unparse(node)}")
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
        elif isinstance(node, ast.Call) and refs.key(node.func) in comparisons and len(node.args) == 2:
            operands = node.args
        else:
            operands = []
        if operands:
            for left, right in zip(operands, operands[1:]):
                for key, other in ((left, right), (right, left)):
                    if references_id(key):
                        assert not (_has_string(other) or refs.references(other, literals)), (
                            f"{path}:{node.lineno} {ast.unparse(node)}"
                        )
        elif isinstance(node, ast.MatchClass):
            for field, pattern in zip(node.kwd_attrs, node.kwd_patterns, strict=True):
                if field in fields:
                    assert not _has_string(pattern), f"{path}:{node.lineno} literal case for {field}"
        elif isinstance(node, ast.Match) and references_id(node.subject):
            for case in node.cases:
                for pattern in ast.walk(case.pattern):
                    if isinstance(pattern, ast.MatchValue):
                        assert not _has_string(pattern.value), f"{path}:{pattern.lineno} literal case"


@pytest.mark.host
@pytest.mark.parametrize("source", [
    'kind = block.failure_type\nif kind == "none": pass',
    'law_type = read_material_id()\nif law_type == "elastic": pass',
    'FIELD = "failure_type"\nif getattr(block, FIELD) == "none": pass',
    'from builtins import getattr as read\nif read(block, "failure_type") == "none": pass',
    'import builtins as b\nread = b.getattr\nfetch = read\nfetch(dispatch, block.law_type)',
    'if vars(block).get("failure_type") == "none": pass',
    'kind = block.__dict__.get("failure_type", None)\nif kind == "none": pass',
    'if getattr(mat, "law_" + "type") == "law01_" + "elastic": pass',
    'any(k == "future" for k in (mat.law_type,))',
    'for kind in (block.failure_type,):\n    if kind == "none": pass',
    'kinds = [block.failure_type]\nfor kind in kinds:\n    if "none" != kind: pass',
    'for key, kind in [(0, block.fail_type)]:\n    if kind == "none": pass',
    'for _, kind in enumerate([block.fail_type]):\n    if kind == "none": pass',
    'pairs = [(0, block.fail_type)]\nfor _, kind in iter(pairs):\n    if kind == "none": pass',
    'from operator import eq as same\npairs = [(0, block.fail_type)]\n'
    'for _, kind in pairs:\n    if same(kind, "none"): pass',
    'pairs = [(0, block.fail_type)]\nitems = pairs\nany(kind == "none" for _, kind in items)',
    'from operator import eq as same\nif same(block.failure_type, "none"): pass',
    'import operator as op\nsame = op.eq\ncheck = same\nif check("none", block.fail_type): pass',
    'import operator as op\nfor kind in [block.failure_type]:\n    if op.ne(kind, "none"): pass',
    'read = block.__dict__.get\nif read("failure_type") == "none": pass',
    'read = vars(block).__getitem__\nfetch = read\nkind = fetch("law_type")\nif kind == "elastic": pass',
    'FIELD = "failure_type"\nclass C:\n    FIELD = "label"\n'
    '    bad = [block.__dict__.get(FIELD) == "none" for block in blocks]',
    'FIELD = "label"\nclass C:\n    FIELD = "failure_type"\n'
    '    bad = [x for x in (vars(block)[FIELD] == "none",)]',
    'FIELD = "law_type"\ndef other(): FIELD = "label"\nif vars(block)[FIELD] == "elastic": pass',
    'def other(): FIELD = "label"\ndef check():\n    FIELD = "failure_type"\n'
    '    kind = vars(block).get(FIELD)\n    if kind == "none": pass',
    'FIELD = "label"\ndef outer():\n    FIELD = "law_type"\n    def inner():\n'
    '        key = FIELD\n        if vars(block)[key] == "elastic": pass',
    'FIELD = "failure_type"\nclass C:\n    FIELD = "label"\n    def check(self):\n'
    '        if vars(block)[FIELD] == "none": pass',
    'FIELD = "failure_type"\nlabels = [FIELD for FIELD in labels]\nif vars(block)[FIELD] == "none": pass',
    'if vars(block)["failure_type"] == "none": pass',
    'FIELD = "law_type"\nkind = vars(block)[FIELD]\nif kind == "elastic": pass',
    'FIELD = "failure_type"\n{"none": fn}.get(block.__dict__[FIELD])',
    'if (kind := block.failure_type) and kind == "none": pass',
    'mapping = dict(none=fn)\nmapping.get(block.failure_type)',
    'src = dict(none=cb)\nd = {}\nd.update(src)\nd.get(block.failure_type)',
    'make = dict\nsrc = make(none=cb)\nd = {}\nd.update(src)\nd.get(block.failure_type)',
    'src = dict(none=cb)\nd = {}\nput = d.update\nput(src)\nd.get(block.failure_type)',
    'from builtins import dict as make\nsrc = make(none=cb)\nd = {}\nput = d.update\nput(src)\nd.get(block.failure_type)',
    'import builtins as b\nmake = b.dict\nsrc = make(none=cb)\nd = {}\nput = d.update\nput(src)\nd.get(block.failure_type)',
    'constructors = [dict]\nmake = constructors[0]\nd = make(none=cb)\nd.get(block.failure_type)',
    'import builtins as b\nmake = getattr(b, "dict")\nsrc = make(none=cb)\nd = {}\nput = d.update\nput(src)\nd.get(block.failure_type)',
    'make = dict\ntable = make(law01_elastic=cb)\ntable.get(mat.law_type)',
    'table = {}\ntable["none"] = cb\ntable.get(block.failure_type)',
    'table = {}\nput = table\nput["none"] = fn\ntable[block.failure_type]()',
    'table = {}\ntable.update(none=cb)\ntable.get(block.failure_type)',
    'table = {}\ntable |= {"none": cb}\ntable[block.failure_type]',
    'key = "none"\ntable = {}\ntable[key] = cb\nlookup = table.get\nlookup(block.failure_type)',
    'match block:\n    case ElementBlock(failure_type="none"): pass',
    'match block:\n    case ElementBlock(failure_type=kind) if kind == "none": pass',
    'match block:\n    case ElementBlock(law_type="future" | "other"): pass',
    'dict([("none", fn)])[block.failure_type]()',
    'KEY = "none"\nmapping = {KEY: fn}\nmapping[block.failure_type]()',
    'mapping = {"none": fn}\nlookup = mapping.get\nlookup(block.failure_type)',
    'lookup = dict(future=fn).get\nfind = lookup\nfind(mat.law_type)',
    'lookup = dispatch.__getitem__\nlookup(p.prop_type)',
    '{"none": fn}.get(block.failure_type)',
    'mapping = {"future": fn}\nlookup = mapping\nlookup[mat.law_type]()',
    'if prop.prop_type == "beam": pass',
    'dispatch[p.prop_type](p)',
    'kind = p.prop_type\ndispatch[kind](p)',
    'kind = p.prop_type\n{"beam": fn}.get(kind)',
    'kind = getattr(p, "prop_type")',
    'getattr(dispatch, p.prop_type)(p)',
    'kind = p.prop_type\ngetattr(dispatch, kind)(p)',
    'if str.startswith(p.prop_type, "beam"): pass',
    'kind = p.prop_type\nif str.endswith(kind, "beam"): pass',
    'if mat.law_type.startswith("law"): pass',
    'if m.law_type.find("law36") >= 0: pass',
    'find = m.law_type.find; find("law36") >= 0',
    'kind = m.fail_type\nif str.rfind(kind, "fail") != -1: pass',
    'name = block.failure_type\nif name.startswith("fail_"): pass',
    'match block.law_type:\n    case "law99_future": pass',
    'if mat.law_type == "future_plastic": pass',
    'a, b = mat.law_type, block.failure_type\nALLOWED = {"law99_future"}\nif a in ALLOWED: pass',
    'a, b = mat.law_type, block.failure_type\nkind = b\nif "unregistered" != kind: pass',
    'kind = spec.fail_type\nmatch kind:\n    case "new" | "other": pass',
])
def test_id_dispatch_mutations(source: str) -> None:
    with pytest.raises(AssertionError, match="solver.py"):
        _check_id_dispatch(ast.parse(source), Path("solver.py"))


@pytest.mark.host
@pytest.mark.parametrize("source", [
    'def first(block): kind = block.failure_type\ndef other(kind): return kind == "label"',
    'def first():\n    for kind in (block.fail_type,): pass\ndef other(kind): return kind == "none"',
    'from operator import eq as same\ndef other(same): return same(block.fail_type, "none")',
    'def first(): tag = "none"\ndef other(tag): return block.failure_type == tag',
    'def first(): table = {"none": fn}\ndef other(table): return table.get(block.failure_type)',
    'table = {}\ndef other(table):\n    put = table\n    put["none"] = fn\ntable[block.failure_type]()',
    'def first(): read = block.__dict__.get\ndef other(read): return read("failure_type") == "none"',
    'def first(): read = getattr\ndef other(read): return read(block, "failure_type")',
    'FIELD = "label"\nclass C:\n    FIELD = "failure_type"\n'
    '    ok = [vars(block)[FIELD] == "none" for block in blocks]',
    'read = block.__dict__.get\nregistry[read("failure_type")]',
    'from builtins import dict as make\ndef f(make):\n    d = make(none=cb)\n    d.get(block.failure_type)',
    'import builtins as b\ndef f(b):\n    d = b.dict(none=cb)\n    d.get(block.failure_type)',
    'from other import dict as make\nd = make(none=cb)\nd.get(block.failure_type)',
])
def test_dispatch_preserves_lexical_scope(source: str) -> None:
    _check_id_dispatch(ast.parse(source), Path("solver.py"))


@pytest.mark.host
def test_id_dispatch_allows_registry_lookup() -> None:
    tree = ast.parse("mapping = dict(registry)\nlookup = mapping.get\nlookup(block.failure_type)")
    _check_id_dispatch(tree, Path("solver.py"))
    _check_id_dispatch(ast.parse('registry[vars(block)["failure_type"]]'), Path("solver.py"))
    _check_id_dispatch(ast.parse('registry.get(vars(block).get("failure_type"))'), Path("solver.py"))
    _check_id_dispatch(ast.parse(
        'FIELD = "failure_type"\ndef check():\n    FIELD = "label"\n'
        '    if vars(block).get(FIELD) == "none": pass'
    ), Path("solver.py"))


@pytest.mark.host
@pytest.mark.parametrize("source", [
    "A, B = (ElasticMaterial, HillMaterial)\nchk = isinstance\nchk(mat, B)",
    "BAD = (ElasticMaterial,)\nchk = isinstance\nchk(mat, BAD)",
    "chk, cls = isinstance, HillMaterial\nchk(mat, cls)",
])
def test_class_dispatch_mutations(source: str) -> None:
    with pytest.raises(AssertionError, match="materials.py"):
        _check_class_dispatch(ast.parse(source), {"ElasticMaterial", "HillMaterial"}, Path("model/materials.py"))


@pytest.mark.host
def test_private_subclass_dispatch_mutation() -> None:
    class Base:
        pass

    class _PrivateLaw(Base):
        pass

    class PublicLaw(_PrivateLaw):
        pass

    assert _public_subclasses(Base) == {PublicLaw}
    names = {cls.__name__ for cls in _subclasses(Base)}
    with pytest.raises(AssertionError, match="_PrivateLaw"):
        _check_class_dispatch(ast.parse("isinstance(mat, _PrivateLaw)"), names, Path("solver.py"))


@pytest.mark.host
@pytest.mark.parametrize(("statement", "flag"), [
    ("from typing import TYPE_CHECKING", "TYPE_CHECKING"),
    ("from typing import TYPE_CHECKING as TC", "TC"),
    ("import typing as tp", "tp.TYPE_CHECKING"),
])
def test_type_checking_edges(statement: str, flag: str) -> None:
    source = f"{statement}\nif {flag}:\n    import b\nelse:\n    import c"
    imports = _imports_in_tree(ast.parse(source), "pkg", runtime_only=True)
    edges = set(imports) & {"b", "c"}
    assert edges == {"c"}
    graph = {"a": edges, "b": {"a"}, "c": set()}
    assert tuple(TopologicalSorter(graph).static_order()) == ("c", "a", "b")
    source = f"def first():\n    {statement}\ndef other({flag.split('.')[0]}):\n    if {flag}:\n        import b"
    assert "b" in _imports_in_tree(ast.parse(source), "pkg", runtime_only=True)


@pytest.mark.host
@pytest.mark.parametrize("source", [
    "from typing import TYPE_CHECKING\nTYPE_CHECKING = True\nif TYPE_CHECKING:",
    "from typing import TYPE_CHECKING as TC\nif enabled: TC = True\nif TC:",
    "import typing as tp\ntp = settings\nif tp.TYPE_CHECKING:",
    "import typing as tp\ntp.TYPE_CHECKING = True\nif tp.TYPE_CHECKING:",
    "import typing as t\nother = t\nother.TYPE_CHECKING = True\nif t.TYPE_CHECKING:",
    'import typing as t\nother = t\nsetattr(other, "TYPE_CHECKING", True)\nif t.TYPE_CHECKING:',
    'import typing as t\nput = setattr\nput(t, "TYPE_CHECKING", True)\nif t.TYPE_CHECKING:',
    'import typing as t\nfrom builtins import setattr as put\nput(t, "TYPE_CHECKING", True)\nif t.TYPE_CHECKING:',
    "import typing as t\nother = t\nother.TYPE_CHECKING = True\nfrom typing import TYPE_CHECKING\nif TYPE_CHECKING:",
])
def test_rebound_type_checking_retains_runtime_import(source: str) -> None:
    tree = ast.parse(f"{source}\n    import miniexp.solver")
    assert "miniexp.solver" in _imports_in_tree(tree, "miniexp.model", runtime_only=True)


@pytest.mark.host
@pytest.mark.parametrize("source", [
    'import importlib\nimportlib.import_module("miniexp.solver")',
    'import importlib as lib\nTARGET = "miniexp.solver"\nlib.import_module(TARGET)',
    'from importlib import import_module as load\nload(name="miniexp.solver")',
    'import importlib\nload = importlib.import_module\nload("..solver", __package__)',
    'import importlib\nload = getattr(importlib, "import_module")\nload("miniexp.solver")',
    'import importlib\ngetattr(importlib, "_".join(["import", "module"]))("miniexp.solver")',
    'import importlib\nread = getattr\nread(importlib, "import_module")("miniexp.solver")',
    'import importlib\nfrom builtins import getattr as read\n'
    'load = read(importlib, "import_module")\nload("miniexp.solver")',
    'import importlib\nread = importlib.__dict__.get\nread("import_module")("miniexp.solver")',
    'import importlib\nmethod = "import_module"\nload = getattr(importlib, method)\nload("miniexp.solver")',
    'import importlib\ntarget = "math"\ntarget = "miniexp.solver"\nimportlib.import_module(target)',
    'import importlib\ntarget = "math"\ntarget = choose()\nimportlib.import_module(target)',
    'import importlib as loader\nload = [loader.import_module][0]\nload("miniexp.solver")',
    'import importlib as loader\nloaders = [loader.import_module]\n(load,) = loaders\nload("miniexp.solver")',
    'import importlib\nloaders = [importlib.import_module, log]\n(load, *rest) = loaders\nload("miniexp.solver")',
    'loaders = (log, __import__)\n*rest, load = loaders\nload("miniexp.solver")',
    'loaders = [[__import__, print]]\nload, *rest = loaders[0]\nload("miniexp.solver")',
    'loaders = [print]\nloaders[0] = __import__\nload, *rest = loaders\nload("miniexp.solver")',
    'first, *rest, last = [log, __import__, log]\nrest[0]("miniexp.solver")',
    'items = (log,)\nif enabled: items = (__import__,)\nalias = items\n(load,) = alias\nload("miniexp.solver")',
    'items = [__import__]\nif quiet: items = [log]\nfor load in items: load("miniexp.solver")',
    'items = (__import__, log)\nalias = items\n[load, other] = alias\nload("miniexp.solver")',
    'from importlib import import_module as load\nitems = (load,)\nitems[0]("miniexp.solver")',
    'items = {"load": __import__}\nload = items[key]\nload("miniexp.solver")',
    'items = {"load": __import__}\nitems.get("load")("miniexp.solver")',
    'import importlib as m\nlookup = {}\nlookup["fn"] = m.import_module\nlookup["fn"]("miniexp.solver")',
    'import importlib as m\nlookup = dict()\nlookup["fn"] = m.import_module\nlookup["fn"]("miniexp.solver")',
    'import importlib as m\nlookup = {}\nlookup.update(fn=m.import_module)\nlookup["fn"]("miniexp.solver")',
    'import importlib as m\nsrc = {"fn": m.import_module}\nd = dict(src)\nd["fn"]("miniexp.solver")',
    'import importlib as m\nsrc = {"fn": m.import_module}\nd = {}\nd.update(src)\nd["fn"]("miniexp.solver")',
    'lookup = dict(fn=__import__)\nlookup.get("fn")("miniexp.solver")',
    'from builtins import dict as make\nsrc = make(fn=__import__)\nd = {}\nput = d.update\nput(src)\nd["fn"]("miniexp.solver")',
    'import builtins as b\nmodule = b\nmake = module.dict\nsrc = make(fn=__import__)\nd = dict(src)\nd.get("fn")("miniexp.solver")',
    'lookup = dict()\nother = lookup\nother.update({"fn": __import__})\nlookup.get("fn")("miniexp.solver")',
    'lookup = {}\nput = lookup\nKEY = "fn"\nput[KEY] = __import__\nlookup.get("fn")("miniexp.solver")',
    'items = ([__import__],)\nitems[0][0]("miniexp.solver")',
    '__import__("miniexp.solver")',
])
def test_dynamic_internal_import_mutations(source: str) -> None:
    with pytest.raises(AssertionError, match="dynamic import"):
        _imports_in_tree(ast.parse(source), "miniexp.contact", runtime_only=False)


@pytest.mark.host
@pytest.mark.parametrize("source", [
    'items = [log, __import__]\necho, *rest = items\necho("miniexp.solver")',
    'items = [[__import__], [print]]\nload, *rest = items[1]\nload("miniexp.solver")',
    'items = [print, print]\nitems[1] = __import__\nload, *rest = items\nload("miniexp.solver")',
    'items = [print]\ndef other(items): items[0] = __import__\nload, *rest = items\nload("miniexp.solver")',
    'items = {"log": print}\nitems["fn"] = __import__\nitems["log"]("miniexp.solver")',
    'items = dict(log=print)\nitems.update(fn=__import__)\nitems["log"]("miniexp.solver")',
    'src = dict(fn=__import__, log=print)\nd = dict(src)\nd.update(d)\nd["log"]("miniexp.solver")',
    'items = dict(fn=print)\ndef other(items): items.update(fn=__import__)\nitems["fn"]("miniexp.solver")',
    'items = {"fn": print}\ndef other(items): items["fn"] = __import__\nitems["fn"]("miniexp.solver")',
    'items = [__import__, log]\n*rest, echo = items\necho("miniexp.solver")',
    'first, *rest, last = [__import__, log, __import__]\nrest[0]("miniexp.solver")',
    'items = (log, __import__)\nif enabled: items = (echo,)\nload, *rest = items\nload("miniexp.solver")',
    'items = [__import__]\ndef other(items):\n    load, *rest = items\n    load("miniexp.solver")',
    'def first(): items = [__import__]\ndef other():\n    items = [log]\n    (load,) = items\n    load("miniexp.solver")',
])
def test_dynamic_import_preserves_member_and_scope(source: str) -> None:
    assert not _imports_in_tree(ast.parse(source), "miniexp.contact", runtime_only=False)


@pytest.mark.host
@pytest.mark.parametrize("source, imported", [
    ('import builtins as b\ndef f(b):\n    d = b.dict(fn=__import__)\n    d["fn"]("miniexp.solver")', 'builtins'),
    ('from builtins import dict as make\nd = make(fn=__import__, log=print)\nd["log"]("miniexp.solver")', 'builtins.dict'),
])
def test_builtin_dict_preserves_member_and_scope(source: str, imported: str) -> None:
    assert _imports_in_tree(ast.parse(source), "miniexp.contact", runtime_only=False) == [imported]


@pytest.mark.host
def test_dynamic_external_import_still_visible_to_layer_checks() -> None:
    tree = ast.parse('import importlib\nmodule = importlib.import_module("warp")')
    assert "warp" in _imports_in_tree(tree, "miniexp.model", runtime_only=True)
    tree = ast.parse(
        'import importlib\ndef first(): load = importlib.import_module\n'
        'def other(load): return load("miniexp.solver")'
    )
    assert _imports_in_tree(tree, "miniexp.model", runtime_only=True) == ["importlib"]
    tree = ast.parse('import importlib\nitems = [importlib.import_module, log]\nitems[1]("miniexp.solver")')
    assert _imports_in_tree(tree, "miniexp.model", runtime_only=True) == ["importlib"]
    tree = ast.parse('items = [__import__, log]\n(load, echo) = items\necho("miniexp.solver")\nload("warp")')
    assert _imports_in_tree(tree, "miniexp.model", runtime_only=True) == ["warp"]


# OpenCourant hm_cfg_files/config/CFG/radioss2026/INTER/inter_type{7,25}.cfg,
# radioss2023/INTER/inter_type24.cfg and starter/source/interfaces/int07/hm_read_inter_type07.F
# use both public card names and older reader aliases for the same switches.
_CONTACT_FLAGS = {
    "type2", "type7", "type11", "type24", "type25", "idel11", "line_ids", "line_idm",
    "spotflag", "isearch", "idel2",
    "wflag", "ibuc", "iproj", "surf_ids", "grnd_ids",
    "istf", "type7_istf", "ithe", "i_th", "igap", "iedge", "multimp", "ibag",
    "idel", "idel7", "icurv", "iadm", "itied", "ists", "irem_gap", "irem_i2",
    "ikrem", "icog", "ibc", "deactivate_x_bc", "deactivate_y_bc", "deactivate_z_bc",
    "inacti", "inactiv", "ivis2", "ifric", "ifiltr", "iform", "ithe_form", "iform1",
    "nradm", "isensor", "sens_id", "fric_id", "fct_idf", "fct_idk", "fct_id_k",
    "crx_fun", "type7_n1", "type7_n2", "iedge_type19",
    "igap0", "ishape", "ipstif", "ithick", "ipen", "ipen0", "ipen_max", "ilev",
    "type24_idel", "type24_iedge", "type24_edge_angle", "stfac_mdt", "dtstif", "tpressfit",
    "modfr", "ifq",
}


_MOTION_FLAGS = {"icoor", "ascale_x", "fscale_y", "skew_id"}
_LOAD_FLAGS = {"ipinch", "itypfun", "ascalex", "fscaley"}


def _check_format_neutral_ir(tree: ast.Module, path: Path = Path("model/contact.py")) -> None:
    """Radioss flags must be resolved into semantic options at the reader boundary."""
    refs = _References(tree)
    for node in ast.walk(tree):
        name = _referenced_name(node, refs.strings)
        if isinstance(node, (ast.arg, ast.keyword)):
            name = node.arg
        names = (_string_values(node, refs.strings, refs)
                 if isinstance(node, ast.expr) and name is None else (name,))
        for candidate in names:
            if not candidate:
                continue
            # Dispatch keys omit the leading slash and numeric ID/unit suffixes.
            key = candidate.strip().strip("/").lower()
            if key in _CONTACT_FLAGS or key in _MOTION_FLAGS or key in _LOAD_FLAGS or key in {
                "ispher", "ioptoff", "iexpams", "ifail", "surf_id", "grnd_id",
            } or re.fullmatch(
                r"(?:(?:inter/)?type[0-9]+|line/edge|impvel|impdisp|th/node|rbody|"
                r"grav|pload|skew/fix|surf/seg|prop/(?:type0?4|spring)|spring/[0-9]+)(?:/[0-9]+)*", key
            ) or candidate.strip().lower() == "/spring":
                raise AssertionError(f"{path}:{node.lineno} Radioss flag {candidate}")


@pytest.mark.host
@pytest.mark.parametrize("expr", [
    "'/RBODY/2'", "'RBODY'", "m.Ispher", "m.Ioptoff", "m.Iexpams", "m.Ifail",
    "'/RBODY/42/0'", "'rbody/8/0/12'", "f'/RBODY/{number}/0'",
    "'/IMPDISP/9'", "'IMPVEL'", "'TH/NODE'", "getattr(m, 'Icoor')",
    "m.Ascale_x", "m.Fscale_y", "m.skew_ID",
    "'/GRAV/12'", "'PLOAD'", "'skew/fix/1/0'", "f'/SURF/SEG/{number}'",
    "m.Ipinch", "getattr(m, 'ITYPFUN')", "m.Ascalex", "getattr(m, 'Fscale' + 'y')",
    "m.ipinch", "m.Itypfun", "getattr(m, 'ASCALEx')", "m.fScaleY",
])
def test_motion_ir_rejects_reader_dispatch(expr: str) -> None:
    with pytest.raises(AssertionError, match="Radioss flag"):
        _check_format_neutral_ir(ast.parse(f"if m.kind == {expr}: pass"))


@pytest.mark.host
def test_contact_ir_format_neutral() -> None:
    for path in _shared_layer_paths():
        _check_format_neutral_ir(_without_docstrings(path), path)


@pytest.mark.host
@pytest.mark.parametrize("keyword", sorted(
    {key for key in STARTER_PARSERS if key.startswith(("INTER/", "LINE/"))} | {"INTER/TYPE2"}
))
def test_contact_ir_keyword_mutations(keyword: str) -> None:
    for spelling in (keyword, f"/{keyword}", f"/{keyword.lower()}/17"):
        with pytest.raises(AssertionError, match="Radioss flag"):
            _check_format_neutral_ir(ast.parse(f"if spec.formulation == {spelling!r}: pass"))


@pytest.mark.host
@pytest.mark.parametrize("keyword", ["/PROP/TYPE4", "PROP/TYPE04/7", "/PROP/SPRING", "/SPRING/3", "/spring"])
def test_spring_ir_rejects_reader_keys(keyword: str) -> None:
    path = REPO_ROOT / "miniexp/model/_spring_exclusions.py"
    with pytest.raises(AssertionError, match="Radioss flag"):
        _check_format_neutral_ir(ast.parse(f"if block.elem_type == {keyword!r}: pass"), path)
    _check_format_neutral_ir(ast.parse('if block.elem_type == "spring": pass'), path)


@pytest.mark.host
def test_contact_ir_excludes_keyword_docstrings(tmp_path: Path) -> None:
    path = tmp_path / "contact.py"
    path.write_text(
        '"/INTER/TYPE11"\nclass C:\n    "TYPE19"\ndef resolve():\n    "/LINE/EDGE"\n    return "edge"\n',
        encoding="utf-8",
    )
    _check_format_neutral_ir(_without_docstrings(path), path)


@pytest.mark.host
@pytest.mark.parametrize("expr", [
    'f"/INTER/TYPE{i:02d}"', '"/INTER/TYPE{}".format(i)', '"/INTER/TYPE{0:02d}".format(i)',
    '"/INTER/TYPE" + str(i)', '"/INTER/TYPE%02d" % i',
    '"/INTER/TYPE%02d/%d" % (i, 42)', 'f"/INTER/TYPE{i:02d}/{iid}"',
])
def test_contact_ir_decimal_formats(expr: str) -> None:
    source = f"for i in (7, 11): key = {expr}"
    with pytest.raises(AssertionError, match="Radioss flag"):
        _check_format_neutral_ir(ast.parse(source))
    _check_format_neutral_ir(ast.parse(source.replace("/INTER/TYPE", "panel")))
    _check_format_neutral_ir(ast.parse(f"def label(i): return {expr}"))


@pytest.mark.host
@pytest.mark.parametrize("source", [
    "class PenaltyContact:\n    istf: int = 0",
    "self.Igap = 1",
    "def build(idel7): pass",
    'getattr(spec, "Inacti")',
    'getattr(spec, "".join(("Spot", "flag")))',
    'getattr(spec, "".join(["Spot", "fl" + "ag"]))',
    'parts = ["Spot", "flag"]\ngetattr(spec, "".join(parts))',
    'SEP = "_"\ngetattr(spec, SEP.join(["Irem", "i2"]))',
    'PREFIX = "Ig"\ngetattr(spec, PREFIX + "ap0")',
    'prefix = "i"\nspec.__dict__[f"{prefix}shape"]',
    'for prefix in ["Ip"]:\n    getattr(spec, prefix + "stif")',
    'if spec.formulation == "type7": pass',
    'if spec.formulation == "type11": pass',
    'if spec.formulation == "type2": pass',
    'if spec.formulation == "TYPE19": pass',
    'if spec.formulation == "TYPE2": pass',
    'for i in (11, 25): keyword = f"/INTER/TYPE{i}"',
    'for i in (11, 25): keyword = f"TYPE{i:d}"',
    'for i in (11, 25): keyword = f"TYPE{i!s}"',
    'ids = (19, 2)\nfor i in ids: keyword = "TYPE%d" % i',
    'ids = []\nif enabled: ids = [11]\nfor i in ids: keyword = "/INTER/TYPE%02d" % i',
    'prefix = "/INTER/"\nif kind == prefix + "TYPE19": pass',
    "def resolve(idel11): pass",
    'offset = formulation == "TYPE24"',
    'kind = "type" + "25"',
    'kind = f"type{24}"',
    'kind = "type%d" % 24',
    "PenaltyContact(inacti=1000)",
    *(f"class PenaltyContact:\n    {flag}: int = 0" for flag in (
        "Istf", "Igap", "Idel", "Idel7", "Inacti", "Iform", "Ifric", "Ifiltr",
        "Spotflag", "Isearch", "Idel2",
        "WFLAG", "IBUC", "IPROJ", "surf_IDs", "grnd_IDs",
        "Ithe", "Iadm", "Icurv", "Irem_gap", "Irem_i2", "Ibag", "Iedge", "Ivis2",
        "Multimp", "Itied", "Ists", "IBC", "Ithe_form", "Nradm", "Fric_ID",
        "Igap0", "Ishape", "IPSTIF", "Ithick", "Ipen0", "Ipen_max", "ILEV", "TYPE24_Idel",
        "TYPE24_Iedge", "STFAC_MDT", "DTSTIF", "Tpressfit", "MODFR", "IFQ",
    )),
])
def test_contact_ir_flag_mutations(source: str) -> None:
    with pytest.raises(AssertionError, match="Radioss flag"):
        _check_format_neutral_ir(ast.parse(source))


@pytest.mark.host
def test_mutated_join_parts_are_not_constants() -> None:
    _check_format_neutral_ir(ast.parse('parts = ["Spot", "flag"]\nparts[0] = "my"\ngetattr(spec, "".join(parts))'))


def _shared_layer_paths() -> list[Path]:
    root = REPO_ROOT / "miniexp"
    return [
        *sorted((root / "elements").rglob("*.py")),
        *sorted((root / "contact").rglob("*.py")),
        root / "model/core.py", root / "model/entities.py", root / "model/contact.py",
        root / "model/_spring_exclusions.py",
        root / "model/motion.py", root / "model/history.py", root / "model/rigid.py", root / "model/loads.py",
        root / "model/edge_contact.py", root / "model/shell_edges.py", root / "model/tied.py",
        root / "solver.py", root / "motion.py", root / "node_history.py",
        root / "rigid.py", root / "_rigid_kernels.py",
        root / "_solver_kernels.py", root / "_contact_orchestrator.py",
        root / "resources.py",
    ]


def _check_concrete_references(tree: ast.Module, path: Path, forbidden: set[str]) -> None:
    refs = _References(tree)
    for node in ast.walk(tree):
        where = f"{path}:{getattr(node, 'lineno', 0)}"
        name = _referenced_name(node, refs.strings)
        assert name not in forbidden, f"{where} references {name}"
        if isinstance(node, ast.expr):
            for literal in _string_values(node, refs.strings, refs):
                assert literal not in forbidden, f"{where} hardcodes {literal!r}"


@pytest.mark.host
def test_shared_layers_no_concrete_material_or_failure_coupling() -> None:
    """Keep law-specific dispatch in the IR and specs, including future registry entries."""
    from miniexp.model import FailureModel
    from miniexp.materials import MATERIAL_FACTORIES
    from miniexp.materials.failure import FAILURE_FACTORIES

    concrete_ids = set(MATERIAL_FACTORIES) | (set(FAILURE_FACTORIES) - {"none"})
    classes = _subclasses(Material) | _subclasses(FailureModel)
    names = {cls.__name__ for cls in classes}
    root = REPO_ROOT / "miniexp"
    shared = _shared_layer_paths()
    law_modules = {p.stem for p in (root / "materials").glob("law*.py")}
    factories = {factory.__name__ for factory in MATERIAL_FACTORIES.values()}
    failure_factories = {factory.__name__ for factory in FAILURE_FACTORIES.values()}
    forbidden = names | failure_factories | factories | concrete_ids | {"MATERIAL_FACTORIES", "FAILURE_FACTORIES"}
    for path in [*shared, root / "materials/base.py", root / "materials/failure.py"]:
        for imported in _imports_in_file(path):
            assert not imported.startswith("miniexp.materials.law"), f"{path} imports {imported}"
        tree = _without_docstrings(path)
        if path in shared:
            _check_id_dispatch(tree, path)
        _check_concrete_references(tree, path, law_modules | (forbidden if path in shared else factories))

    path = root / "model/materials.py"
    _check_class_dispatch(_without_docstrings(path), names, path)


@pytest.mark.host
@pytest.mark.parametrize("source", [
    'type(m).__name__ == "Elastic" + "Material"',
    'getattr(model, "".join(("Elastic", "Material")))',
    'BASE = "Elastic"\ngetattr(model, BASE + "Material")',
    'BASE = "Other"\ndef f():\n    BASE = "Elastic"\n    return vars(model)[BASE + "Material"]',
    'BASE = "Elastic"\ndef f():\n    prefix = BASE\n    return getattr(model, prefix + "Material")',
    'for prefix in ["Elastic"]:\n    getattr(model, prefix + "Material")',
    'for prefix in ["Elastic", "Hill"]:\n    getattr(model, prefix + "Material")',
    'for prefix in ["Hill", "Elastic"]:\n    getattr(model, f"{prefix}Material")',
    'prefixes = [(0, "Elastic")]\nfor _, prefix in prefixes:\n    getattr(model, prefix + "Material")',
])
def test_concatenated_concrete_class_name(source: str) -> None:
    with pytest.raises(AssertionError, match="ElasticMaterial"):
        _check_concrete_references(ast.parse(source), Path("solver.py"), {"ElasticMaterial"})


@pytest.mark.host
@pytest.mark.parametrize("source", [
    'getattr(m, "{}{}".format("Hyperelastic", "Material"))',
    'getattr(m, "{0}{1}".format("Hyperelastic", "Material"))',
    'for prefix in ("Hyperelastic",): getattr(m, "{}{}".format(prefix, "Material"))',
    'for prefix in ("Other", "Hyperelastic"): getattr(m, "{1}{0}".format("Material", prefix))',
])
def test_formatted_concrete_class_name(source: str) -> None:
    tree = ast.parse(source)
    with pytest.raises(AssertionError, match="HyperelasticMaterial"):
        _check_concrete_references(tree, Path("solver.py"), {"HyperelasticMaterial"})


@pytest.mark.host
@pytest.mark.parametrize("module", ["shell_edges.py", "_spring_exclusions.py"])
@pytest.mark.parametrize("expr", [
    '"future_{}".format("ir_77")',
    '"future_{!s}".format("ir_77")',
    '"future_{0:s}".format("ir_77")',
    '"future_%s" % "ir_77"',
])
def test_contact_shared_layer_rejects_formatted_registry_id(module: str, expr: str) -> None:
    path = REPO_ROOT / "miniexp/model" / module
    assert path in _shared_layer_paths()
    with pytest.raises(AssertionError, match="future_ir_77"):
        _check_concrete_references(ast.parse(f"lookup({expr})"), path, {"future_ir_77"})


@pytest.mark.host
def test_concrete_references_preserve_lexical_scope() -> None:
    tree = ast.parse('BASE = "Elastic"\ndef f(BASE): return getattr(model, BASE + "Material")')
    _check_concrete_references(tree, Path("solver.py"), {"ElasticMaterial"})


@pytest.mark.host
def test_shared_layers_no_concrete_property_coupling() -> None:
    """New sections must not require changes to orchestration or resource planning."""
    from miniexp.model import entities, properties

    names = {cls.__name__ for cls in _subclasses(Property)}
    for path in _shared_layer_paths():
        tree = _without_docstrings(path)
        _check_class_dispatch(tree, names, path)
        _check_concrete_references(tree, path, names)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert all(a.name != "*" for a in node.names), f"{path} uses a wildcard import"
    for name in properties.__all__:
        assert getattr(entities, name) is getattr(properties, name)


@pytest.mark.host
def test_phase_c_one_way_layering_and_warp_free_ir() -> None:
    """Check all import directions, including lazy imports, and the runtime DAG."""
    root = REPO_ROOT / "miniexp"
    assert (root / "model").is_dir() and not (root / "model.py").exists()
    layers = ("precision", "model", "materials", "elements", "contact", "resources", "solver", "io")
    rank = {name: i for i, name in enumerate(layers)}
    rank["motion"] = rank["node_history"] = rank["solver"]
    rank["rigid"] = rank["_rigid_kernels"] = rank["solver"]
    rank["_solver_kernels"] = rank["solver"]
    rank["_contact_orchestrator"] = rank["solver"]
    modules = {
        ".".join(py.relative_to(REPO_ROOT).with_suffix("").parts).removesuffix(".__init__"): py
        for py in root.rglob("*.py")
    }
    graph = {}
    for module, py in modules.items():
        layer = module.split(".")[1] if module != "miniexp" else None
        assert layer is None or layer in rank, f"Unranked layer {module}"
        runtime = set(_imports_in_file(py, runtime_only=True))
        graph[module] = set()
        for imported in _imports_in_file(py):
            if layer == "model":
                assert imported.split(".")[0] != "warp", f"{module} imports {imported}"
            if imported.split(".")[0] != "miniexp":
                continue
            # From-imports can denote either a submodule or an exported symbol.
            target = imported if imported in modules else imported.rpartition(".")[0]
            assert target in modules, f"{module}: unresolved {imported}"
            if layer is not None:
                assert target != "miniexp" and rank[target.split(".")[1]] <= rank[layer], (
                    f"{module} imports {imported}"
                )
            assert module != "miniexp.model.material_base", imported
            if module == "miniexp.model.failures":
                assert target == "miniexp.model.material_base", imported
            if module == "miniexp.model.shell_materials":
                assert target != "miniexp.model.materials", imported
            if module == "miniexp.model.properties":
                assert target not in {"miniexp.model.core", "miniexp.model.entities"}, imported
            if imported in runtime:
                graph[module].add(target)
    # CycleError includes the actual loop in its diagnostic.
    assert len(tuple(TopologicalSorter(graph).static_order())) == len(modules)

    _check_resource_imports(ast.parse((root / "resources.py").read_text(encoding="utf-8")))


def _check_resource_imports(tree: ast.Module) -> None:
    allowed = {
        statement for fn in tree.body if isinstance(fn, ast.FunctionDef)
        and fn.name == "query_device_memory" for statement in fn.body
    }
    for node, module in _import_edges(tree, "miniexp"):
        if module.split(".")[0] == "warp":
            assert node in allowed, f"resources.py:{node.lineno} Warp outside query_device_memory"


@pytest.mark.host
@pytest.mark.parametrize("source", [
    "import warp",
    "def helper():\n    import warp as wp",
    "def estimate():\n    if enabled:\n        from warp import array",
    'def estimate():\n    return __import__("warp")',
    "def query_device_memory():\n    def helper():\n        import warp",
])
def test_resource_import_mutations(source: str) -> None:
    with pytest.raises(AssertionError, match="Warp outside query_device_memory"):
        _check_resource_imports(ast.parse(source))


@pytest.mark.host
def test_phase_c_warp_free_import_guard() -> None:
    """Verify miniexp.model and miniexp.resources estimator import cleanly without Warp."""
    code = (
        "import sys; sys.modules['warp'] = None; "
        "from miniexp.model import Model, SolidProperty, Property, EnergyHistory; "
        "from miniexp.resources import estimate_model_memory, query_host_memory; "
        "m = Model('no_warp'); m.add_nodes([[0,0,0],[1,0,0]]); "
        "est = estimate_model_memory(m, [], 'float64'); "
        "assert est.total_bytes > 0; "
        "h = query_host_memory(); assert h.total_bytes > 0; "
        "print('OK', est.total_bytes, h.total_bytes)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "OK " in proc.stdout


def test_phase_c_handler_stateless_and_rot_bc_rejected() -> None:
    """Verify Hex8Handler leak fix, Property base class, OutputSink injection, and rot BC fail-fast."""
    prop = SolidProperty(prop_id=1, name="s")
    assert isinstance(prop, Property) and prop.prop_type == "solid" and prop.itetra4 == 0

    m = Model("single_hex")
    m.add_nodes([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ])
    m.add_property(prop)
    m.add_material(ElasticMaterial(mat_id=1, name="el", rho=7800.0, E=2e11, nu=0.3))
    m.add_part(Part(part_id=1, name="p", property_id=1, material_id=1))
    m.add_elements("hex8", part_id=1, conn=[[0, 1, 2, 3, 4, 5, 6, 7]])
    m.add_inivel([4, 5, 6, 7], vz=-1.0)
    m.output = OutputRequest(t_end=1e-4, dt_max=1e-5, dt_vtk=5e-5, max_cycles=5)

    class _MemorySink:
        def __init__(self) -> None:
            self.frames: List[float] = []
            self.finalized = False

        def write_frame(
            self,
            step_index: int,
            time: float,
            points: np.ndarray,
            cell_blocks: Sequence[tuple[str, np.ndarray]] = (),
            point_data: Optional[Dict[str, np.ndarray]] = None,
            cell_data: Optional[Dict[str, np.ndarray]] = None,
        ) -> None:
            self.frames.append(time)

        def finalize(self, history: EnergyHistory):
            self.finalized = True
            return None, None

    sink = _MemorySink()
    solver = Solver(m, SolverConfig(device="cpu", precision="float64"))
    handler = get_element_handler("hex8")
    assert not hasattr(handler, "_nodes_cache")
    assert handler.nodes_per_elem == 8
    assert not hasattr(handler, "has_rotational_dofs")
    assert not solver.has_rotational_dofs
    assert all(bs._x0_init is None for _, bs in solver.block_states)
    res = solver.run(output_sink=sink)
    assert sink.finalized and len(sink.frames) >= 2 and res.cycles == 5

    # Rotational BC via Python API must fail fast (never silently ignored)
    m_rot = Model("rot_bc")
    m_rot.add_nodes([[0, 0, 0]])
    m_rot.add_point_mass([0], [1.0])
    m_rot.add_bc([0], fix_rx=True)
    with pytest.raises(ValueError, match="Rotational boundary conditions"):
        Solver(m_rot, SolverConfig(device="cpu"))


@pytest.mark.host
def test_phase_c_resource_planning_no_silent_downgrade() -> None:
    """Verify byte scaling, GPU->CPU fallback preserving precision, and explicit OOM errors."""
    m = Model("res_test")
    coords = np.zeros((1000, 3), dtype=np.float64)
    m.add_nodes(coords)
    m.add_point_mass(np.arange(1000), np.ones(1000))
    est64 = estimate_model_memory(m, [], "float64")
    est32 = estimate_model_memory(m, [], "float32")
    assert est64.total_bytes > est32.total_bytes

    assert is_consumer_fp64_gpu("NVIDIA GeForce RTX 3060 Laptop GPU")
    assert not is_consumer_fp64_gpu("NVIDIA A100-SXM4-80GB")

    tiny_gpu = DeviceMemoryInfo("cuda:0", "NVIDIA GeForce RTX 3060 Laptop GPU", True, 64_000, 64_000, 86, 30)
    big_host = HostMemoryInfo(total_bytes=16 * 1024**3, available_bytes=8 * 1024**3)
    tiny_host = HostMemoryInfo(total_bytes=32_000, available_bytes=32_000)

    # Auto mode falls back to CPU keeping exact float64 precision
    with pytest.warns(ResourceWarning, match="Falling back to CPU RAM"):
        plan = plan_execution(
            m, [], device="auto", precision="float64", memory_buffer_frac=0.15,
            _device_mem_override=tiny_gpu, _host_mem_override=big_host,
        )
    assert plan.selected_device == "cpu"
    assert plan.fell_back_to_cpu is True
    assert plan.precision == "float64"

    # Explicit cuda:0 raises MemoryError instead of silently falling back
    with pytest.raises(MemoryError, match="Insufficient memory"):
        plan_execution(
            m, [], device="cuda:0", precision="float64", memory_buffer_frac=0.15,
            _device_mem_override=tiny_gpu, _host_mem_override=big_host,
        )

    # Insufficient host RAM also raises MemoryError
    with pytest.raises(MemoryError, match="Insufficient"):
        plan_execution(
            m, [], device="auto", precision="float64", memory_buffer_frac=0.15,
            _device_mem_override=tiny_gpu, _host_mem_override=tiny_host,
        )

    # Consumer GPU advisory when model fits
    big_gpu = DeviceMemoryInfo("cuda:0", "NVIDIA GeForce RTX 3060 Laptop GPU", True, 6 * 1024**3, 5 * 1024**3, 86, 30)
    ok_plan = plan_execution(
        m, [], device="cuda:0", precision="float64",
        _device_mem_override=big_gpu, _host_mem_override=big_host,
    )
    assert ok_plan.selected_device == "cuda:0" and ok_plan.precision == "float64"
    assert any("consumer GPU" in a for a in ok_plan.advisories)


def _write_scaled_deck(
    tmp_path: Path,
    name: str,
    in_units: tuple[str, str, str],
    work_units: tuple[str, str, str],
) -> tuple[Path, Path]:
    """Generate an identical physical cube impact deck expressed in `in_units`."""
    # Base physical quantities in SI (kg, m, s)
    si_to_in = resolve_unit_scale(("kg", "m", "s"), in_units)
    si_to_wk = resolve_unit_scale(("kg", "m", "s"), work_units)

    L = 0.01 * si_to_in.length
    rho = 7800.0 * si_to_in.density
    E = 200e9 * si_to_in.stress
    A = 300e6 * si_to_in.stress
    B = 400e6 * si_to_in.stress
    C = 5000.0 * si_to_in.strain_rate
    eps0 = 1.0 * si_to_in.strain_rate
    vz = -120.0 * si_to_in.velocity
    t_end = 1.0e-5 * si_to_wk.time

    nodes = [
        (0, 0, 0), (L, 0, 0), (L, L, 0), (0, L, 0),
        (0, 0, L), (L, 0, L), (L, L, L), (0, L, L),
    ]
    lines = [
        "#RADIOSS STARTER",
        "/BEGIN",
        name,
        "      2026         0",
        f"{in_units[0]:>20s}{in_units[1]:>20s}{in_units[2]:>20s}",
        f"{work_units[0]:>20s}{work_units[1]:>20s}{work_units[2]:>20s}",
        "/PART/1",
        "cube",
        "         1         1",
        "/PROP/SOLID/1",
        "solid",
        "        24         2",
        f"{1.5:20.6f}{0.06:20.6f}",
        "/MAT/LAW44/1",
        "steel_cs",
        f"{rho:20.12e}",
        f"{E:20.12e}{0.3:20.12e}",
        f"{A:20.12e}{B:20.12e}{0.4:20.12e}{0.0:20.12e}{0.0:20.12e}",
        f"{C:20.12e}{5.0:20.12e}{1:10d}",
        "/FAIL/JOHNSON/1",
        f"{0.2:20.12e}{0.3:20.12e}{-1.5:20.12e}{0.01:20.12e}{0.0:20.12e}",
        f"{eps0:20.12e}{0:10d}{1:10d}{0.0:20.12e}",
        "/NODE",
    ]
    for i, (x, y, z) in enumerate(nodes, start=1):
        lines.append(f"{i:10d}{x:20.12e}{y:20.12e}{z:20.12e}")
    lines += [
        "/BRICK/1",
        "         1         1         2         3         4         5         6         7         8",
        "/GRNOD/NODE/1",
        "bottom",
        "         1         2         3         4",
        "/GRNOD/NODE/2",
        "all",
        "         1         2         3         4         5         6         7         8",
        "/BCS/1",
        "fix_z",
        "   001 000         0         1",
        "/INIVEL/TRA/1",
        "vel",
        f"{0.0:20.12e}{0.0:20.12e}{vz:20.12e}{2:10d}",
        "/RWALL/PLANE/1",
        "wall",
        "         0         0         2         0",
        f"{0.0:20.6f}{'':20s}{0.0:20.6f}",
        f"{0.0:20.12e}{0.0:20.12e}{0.0:20.12e}",
        f"{0.0:20.12e}{0.0:20.12e}{L:20.12e}",
        "/END",
    ]
    sp = tmp_path / f"{name}_0000.rad"
    ep = tmp_path / f"{name}_0001.rad"
    sp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ep.write_text(f"/RUN/{name}/1\n{t_end:20.12e}\n/END\n", encoding="utf-8")
    return sp, ep


def test_phase_c_commercial_unit_invariance(tmp_path: Path) -> None:
    """Identical physics in consistent & auto-converted units must agree to < 1e-11 (float64)."""
    configs = [
        ("si", ("kg", "m", "s"), ("kg", "m", "s")),
        ("mg_mm_s", ("Mg", "mm", "s"), ("Mg", "mm", "s")),
        ("g_mm_ms", ("g", "mm", "ms"), ("g", "mm", "ms")),
        ("conv_si_to_mg", ("kg", "m", "s"), ("Mg", "mm", "s")),
        ("conv_g_to_si", ("g", "mm", "ms"), ("kg", "m", "s")),
    ]
    ref = None
    for name, in_u, wk_u in configs:
        sp, ep = _write_scaled_deck(tmp_path, name, in_u, wk_u)
        model = load_rad(sp, ep)
        res = Solver(model, SolverConfig(device="cpu", precision="float64")).run()
        to_si = resolve_unit_scale(wk_u, ("kg", "m", "s"))
        disp_si = (res.x - res.x0) * to_si.length
        vm_si = res.cell_fields["von_mises"] * to_si.stress
        ep_val = res.cell_fields["eff_plastic_strain"]
        dmg = res.cell_fields["damage"]
        ie_si = res.energy_history.records[-1].internal_energy * to_si.energy
        cur = (res.cycles, disp_si, vm_si, ep_val, dmg, ie_si)
        if ref is None:
            ref = cur
            assert vm_si[0] > 0.0 and ep_val[0] > 0.0 and dmg[0] > 0.0
        else:
            assert cur[0] == ref[0], f"{name}: cycle mismatch {cur[0]} vs {ref[0]}"
            assert np.max(np.abs(cur[1] - ref[1])) <= 1e-11 * max(1e-12, float(np.max(np.abs(ref[1]))))
            assert np.max(np.abs(cur[2] - ref[2])) <= 1e-11 * max(1.0, float(np.max(np.abs(ref[2]))))
            assert np.max(np.abs(cur[3] - ref[3])) <= 1e-11
            assert np.max(np.abs(cur[4] - ref[4])) <= 1e-11
            assert abs(cur[5] - ref[5]) <= 1e-11 * max(1.0, abs(ref[5]))


def _assert_forward_options(node: ast.expr, location: str) -> None:
    assert isinstance(node, ast.Dict), f"{location} needs explicit Warp options"
    options = ast.literal_eval(node)
    for key in ("fuse_fp", "enable_backward"):
        assert options.get(key) is False, f"{location} must set {key}=False"


def _warp_names(tree: ast.Module, refs: _References) -> dict[ast.expr, str]:
    """Normalize member reads before interpreting calls as Warp registrations."""
    modules: set[_Symbol] = set()
    names: dict[_Symbol, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(refs.symbols[a] for a in node.names if a.name == "warp")
        elif isinstance(node, ast.ImportFrom) and node.module == "warp":
            names.update((refs.symbols[a], a.name) for a in node.names)
    loaders = refs.aliases({"__import__"}, direct=True)
    for key, value in refs.assignments:
        if not isinstance(value, ast.Call) or _import_name(value, refs) != "warp":
            continue
        func = value.func
        if ((isinstance(func, ast.Name) and refs.key(func) in loaders)
                or (isinstance(func, ast.Attribute) and func.attr == "import_module"
                    and refs.imports.get(refs.key(func.value)) == "importlib")):
            modules.add(key)
    if not modules and not names:
        return {}
    modules = refs.aliases(modules, direct=True)
    namespace = refs.aliases({"vars"}, direct=True)

    def is_warp(base: ast.expr) -> bool:
        if refs.key(base) in modules:
            return True
        for source in refs.origins(base):
            if isinstance(source, ast.Attribute) and source.attr == "__dict__" and refs.key(source.value) in modules:
                return True
            if (isinstance(source, ast.Call) and refs.key(source.func) in namespace
                    and len(source.args) == 1 and refs.key(source.args[0]) in modules):
                return True
        return False

    reads = {}
    for node in ast.walk(tree):
        for base, member in refs.members(node):
            if is_warp(base):
                reads[node] = member
    while True:
        before = len(names)
        for key, value in refs.assignments:
            name = reads.get(value) or names.get(refs.key(value))
            if name:
                names.setdefault(key, name)
        if len(names) == before:
            break
    reads.update((node, names[key]) for node, key in refs.symbols.items()
                 if isinstance(node, ast.Name) and key in names)
    return reads


@pytest.mark.host
@pytest.mark.parametrize("statement, decorator, expected", [
    ('wp = __import__("warp")', "wp.kernel()", "kernel"),
    ("import warp as wp", 'getattr(wp, "ker" + "nel")()', "kernel"),
    ("import warp as w", "w.kernel()", "kernel"),
    ("import warp as wp\nw = wp", "w.kernel()", "kernel"),
    ("import warp as wp\nw = wp\nk = w.kernel", "k()", "kernel"),
    ("import warp as wp\nk = wp.kernel", "k()", "kernel"),
    ('import warp as wp\nk = getattr(wp, "kernel")', "k()", "kernel"),
    ('import warp as wp\nread = wp.__dict__.get\nk = read("kernel")', "k()", "kernel"),
    ('import warp as wp\nmembers = vars(wp)\nf = members["func"]', "f", "func"),
    ('import warp as wp\nfrom builtins import getattr as read\nk = read(wp, "kernel")', "k()", "kernel"),
    ('import warp as wp\nKEY = "func"\nf = getattr(wp, KEY)', "f", "func"),
    ('import warp as wp\nw = wp\ns = getattr(w, "struct")', "s", "struct"),
    ("from warp import func as f", "f", "func"),
    ("from warp import struct", "struct", "struct"),
])
def test_warp_decorator_aliases(statement: str, decorator: str, expected: str) -> None:
    tree = ast.parse(f"{statement}\n@{decorator}\nclass Probe: pass")
    dec, = tree.body[-1].decorator_list
    names = _warp_names(tree, _References(tree))
    assert names[dec.func if isinstance(dec, ast.Call) else dec] == expected


# Keep host edits from invalidating the PTX cache, even for correctly configured kernels.
_HOST_ONLY_MODULES = {
    "miniexp/io/rad/distributed_loads.py",
    "miniexp/elements/hex8.py",
    "miniexp/elements/penta6.py",
    "miniexp/elements/_stabilized_solid.py",
    "miniexp/elements/tet4.py",
    "miniexp/elements/tet10.py",
    "miniexp/elements/_tet_common.py",
    "miniexp/elements/shell4.py",
    "miniexp/elements/tri3.py",
    "miniexp/elements/truss.py",
    "miniexp/elements/beam.py",
    "miniexp/elements/spring.py",
    "miniexp/elements/_common.py",
    "miniexp/contact/penalty.py",
    "miniexp/contact/edge.py",
    "miniexp/contact/surface.py",
    "miniexp/contact/symmetric.py",
    "miniexp/contact/tied.py",
    "miniexp/contact/penalty_tied.py",
    "miniexp/contact/shell_contact.py",
    "miniexp/contact/_shell_edges.py",
    "miniexp/solver.py",
    "miniexp/rigid.py",
    "miniexp/_contact_orchestrator.py",
}


def _check_warp_module(tree: ast.Module, rel: str) -> bool:
    """Validate Warp options and report whether this file defines Warp code."""
    refs = _References(tree)
    strings = refs.strings
    warp = _warp_names(tree, refs)
    if not warp:
        return False
    partials = refs.aliases({"partial"}, direct=True)

    def is_partial(call: ast.Call) -> bool:
        return bool(call.args) and refs.key(call.func) in partials

    def selected(
        expr: ast.expr, seen: frozenset[ast.expr] = frozenset(),
    ) -> Iterator[ast.expr]:
        """Select literal container entries inside out, before applying factory options."""
        if expr in seen:
            return
        seen = seen | {expr}
        if isinstance(expr, ast.Name):
            for value in refs.writes.get(refs.symbols[expr], ()):
                if value is not None:
                    yield from selected(value, seen)
            # A conditional or later assignment cannot rule out a direct Warp import.
            if refs.symbols[expr] not in refs.imports:
                return
        if expr in warp:
            yield expr
            return
        if isinstance(expr, ast.Subscript):
            tables, key = (expr.value,), expr.slice
        elif isinstance(expr, ast.Call) and expr.args and (tables := tuple(refs.tables(expr.func))):
            key = expr.args[0]
        else:
            yield expr
            return
        index = key.value if isinstance(key, ast.Constant) else _string_value(key, strings)
        # An unknown index can select any registered factory in the container.
        for table in tables:
            for container in selected(table, seen):
                if isinstance(container, (ast.Tuple, ast.List)):
                    items = container.elts
                    if isinstance(index, int) and -len(items) <= index < len(items):
                        items = [items[index]]
                    for item in items:
                        yield from selected(item, seen)
                elif container in refs.entries:
                    matched = False
                    for k, item in refs.entries[container]:
                        literal = k.value if isinstance(k, ast.Constant) else _string_value(k, strings)
                        if index is None or literal is None or index == literal:
                            yield from selected(item, seen)
                            matched |= index is not None and index == literal
                    if not matched and isinstance(expr, ast.Call) and len(expr.args) == 2:
                        yield from selected(expr.args[1], seen)

    def resolve(
        expr: ast.expr, seen: frozenset[ast.expr] = frozenset(),
    ) -> Iterator[tuple[str, dict[str, ast.expr]]]:
        """Trace a registration back through factory calls, partials and their aliases."""
        for source in selected(expr, seen):
            if source in warp:
                name = warp[source]
                if name in {"kernel", "func", "struct"}:
                    yield name, {}
                continue
            if not isinstance(source, ast.Call):
                continue
            partial = is_partial(source)
            callee = source.args[0] if partial else source.func
            for name, options in resolve(callee, seen | {source}):
                # partial can bind the function argument itself for a later zero-arg call.
                if len(source.args) > int(partial):
                    options["c" if name == "struct" else "f"] = source.args[int(partial)]
                # Later calls override options bound by earlier partials.
                for kw in source.keywords:
                    if kw.arg is not None:
                        options[kw.arg] = kw.value
                    else:
                        assert isinstance(kw.value, ast.Dict), f"{rel}:{source.lineno} needs explicit options"
                        for key, value in zip(kw.value.keys, kw.value.values, strict=True):
                            assert isinstance(key, ast.Constant) and isinstance(key.value, str), rel
                            options[key.value] = value
                yield name, options

    def registrations() -> Iterator[tuple[bool, ast.expr, str, dict[str, ast.expr]]]:
        module_calls = {
            stmt.value for stmt in tree.body if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Expr))
        }
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for use in node.decorator_list:
                    for name, options in resolve(use):
                        yield node in tree.body, use, name, options
            elif isinstance(node, ast.Call) and not is_partial(node) and node not in warp:
                # Attribute lookup and partial construction alone register nothing.
                for name, options in resolve(node):
                    if "f" in options or "c" in options:
                        yield node in module_calls, node, name, options

    decorators = list(registrations())
    if not decorators:
        return False
    has_future_annotations = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )
    assert not has_future_annotations, f"{rel} must not use 'from __future__ import annotations'"
    calls = [
        node.value for node in tree.body
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and warp.get(node.value.func) == "set_module_options"
    ]
    assert calls, f"{rel} must call wp.set_module_options at module scope"
    for call in calls:
        assert call.args, f"{rel} needs explicit module options"
        _assert_forward_options(call.args[0], rel)
    for at_module_scope, use, name, kw in decorators:
        if name != "kernel":
            continue
        loc = f"{rel}:{use.lineno}"
        backward = kw.get("enable_backward")
        assert isinstance(backward, ast.Constant) and backward.value is False, loc
        module = kw.get("module")
        module_name = _string_value(module, strings)
        if module is not None:
            assert module_name is not None, f"{loc} needs a constant module name"
        unique = module_name == "unique"
        if not at_module_scope:
            assert unique, f"{loc} must use a unique module for a kernel closure"
        if unique:
            assert "module_options" in kw, f"{loc} needs explicit unique module options"
            _assert_forward_options(kw["module_options"], loc)
    assert rel not in _HOST_ONLY_MODULES, f"Host-only module {rel} must not contain @wp.* decorators"
    return True


@pytest.mark.host
@pytest.mark.parametrize("decorator", [
    'getattr(wp, "kernel")()',
    'getattr(wp, "func")',
    'getattr(wp, "struct")',
])
def test_warp_getattr_mutations(decorator: str) -> None:
    tree = ast.parse(f"import warp as wp\n@{decorator}\nclass Probe: pass")
    with pytest.raises(AssertionError, match="set_module_options"):
        _check_warp_module(tree, "probe.py")


@pytest.mark.host
@pytest.mark.parametrize("imports", [
    'import importlib\nw = importlib.import_module("warp")',
    'load = __import__\nw = load("warp")',
    'w = __import__(name="warp")',
])
def test_dynamic_warp_import_requires_options(imports: str) -> None:
    tree = ast.parse(f"{imports}\n@w.kernel()\ndef probe(): pass")
    with pytest.raises(AssertionError, match="set_module_options"):
        _check_warp_module(tree, "probe.py")


@pytest.mark.host
def test_unrelated_module_loader_is_not_warp() -> None:
    tree = ast.parse('w = plugin.import_module("warp")\n@w.kernel()\ndef probe(): pass')
    assert not _check_warp_module(tree, "probe.py")


@pytest.mark.host
@pytest.mark.parametrize("rel", [
    "miniexp/contact/penalty.py", "miniexp/contact/symmetric.py", "miniexp/contact/shell_contact.py",
    "miniexp/contact/_shell_edges.py", "miniexp/io/rad/distributed_loads.py",
])
@pytest.mark.parametrize("assignment, decorator", [
    ("k = wp.kernel(enable_backward=False)", "k"),
    ("from functools import partial\nk = partial(wp.kernel, enable_backward=False)", "k"),
    ("from functools import partial\nK = partial(wp.kernel, enable_backward=False)", "K()"),
    ("import functools\nK = functools.partial(wp.kernel)\nalias = K", "alias(enable_backward=False)"),
    ("k = wp.kernel(enable_backward=False)\nconfigured = k", "configured"),
    ("factories = [wp.kernel]", "factories[0](enable_backward=False)"),
    ("decorators = (wp.kernel(enable_backward=False),)\nk = decorators[0]", "k"),
    ('factories = {"k": wp.kernel}\ntable = factories', 'table["k"](enable_backward=False)'),
    ('factories = {"k": wp.kernel}', 'factories.get("k")(enable_backward=False)'),
    ('factories = {}\nfactories["k"] = wp.kernel', 'factories["k"](enable_backward=False)'),
    ('factories = dict()\nfactories.update(k=wp.kernel)', 'factories["k"](enable_backward=False)'),
    ('src = {"k": wp.kernel(enable_backward=False)}\nd = dict(src)', 'd["k"]'),
    ('src = {"k": wp.kernel(enable_backward=False)}\nd = {}\nd.update(src)', 'd.get("k")'),
    ('from builtins import dict as make\nsrc = make(k=wp.kernel)\nd = {}\nput = d.update\nput(src)',
     'd["k"](enable_backward=False)'),
    ('import builtins as b\nmake = b.dict\nsrc = make(k=wp.kernel(enable_backward=False))\nd = dict(src)', 'd.get("k")'),
    ("", "[[wp.kernel]][0][0](enable_backward=False)"),
])
def test_warp_configured_decorator_in_host_module(rel: str, assignment: str, decorator: str) -> None:
    source = f"import warp as wp\n{assignment}\n@{decorator}\ndef probe(): pass"
    with pytest.raises(AssertionError, match="set_module_options"):
        _check_warp_module(ast.parse(source), rel)
    options = 'wp.set_module_options({"fuse_fp": False, "enable_backward": False})'
    # Even fully configured kernels must be visible to the host-only file check.
    with pytest.raises(AssertionError, match="Host-only module"):
        _check_warp_module(ast.parse(f"{source}\n{options}"), rel)


@pytest.mark.host
@pytest.mark.parametrize("source", [
    "def probe(): pass\nprobe = wp.kernel(probe)",
    "def probe(): pass\nregister = wp.kernel\nprobe = register(f=probe)",
    "from functools import partial\nK = partial(wp.kernel, enable_backward=False)\n"
    "@K(enable_backward=True)\ndef probe(): pass",
])
def test_warp_registration_requires_kernel_options(source: str) -> None:
    prefix = "import warp as wp\n"
    with pytest.raises(AssertionError, match="set_module_options"):
        _check_warp_module(ast.parse(prefix + source), "probe.py")
    prefix += 'wp.set_module_options({"fuse_fp": False, "enable_backward": False})\n'
    with pytest.raises(AssertionError, match="probe.py:"):
        _check_warp_module(ast.parse(prefix + source), "probe.py")


@pytest.mark.host
@pytest.mark.parametrize("source", [
    "if cpu: decorate = lambda f: f\n@decorate\ndef probe(): pass",
    "@decorate\ndef probe(): pass\ndecorate = None",
])
def test_rebound_warp_import_still_requires_options(source: str) -> None:
    prefix = "from warp import kernel as decorate\n"
    with pytest.raises(AssertionError, match="set_module_options"):
        _check_warp_module(ast.parse(prefix + source), "probe.py")
    prefix += 'import warp as wp\nwp.set_module_options({"fuse_fp": False, "enable_backward": False})\n'
    with pytest.raises(AssertionError, match="probe.py:"):
        _check_warp_module(ast.parse(prefix + source), "probe.py")


@pytest.mark.host
@pytest.mark.parametrize("registration", [
    "wp.kernel(enable_backward=False)(probe)",
    'wp.__dict__.get("kernel")(enable_backward=False)(probe)',
    'vars(wp)["kernel"](enable_backward=False)(probe)',
    'partial(wp.__dict__["kernel"], enable_backward=False)(probe)',
    "partial(wp.kernel, enable_backward=False)(probe)",
    "partial(partial(wp.kernel, enable_backward=True), enable_backward=False)(probe)",
    "partial(wp.kernel, enable_backward=True)(enable_backward=False)(probe)",
    "partial(wp.kernel, enable_backward=True)(probe, enable_backward=False)",
    "partial(wp.kernel, probe, enable_backward=False)()",
    "partial(wp.kernel, f=probe, enable_backward=False)()",
])
def test_warp_factory_registration_scope(registration: str) -> None:
    imports = "import warp as wp\nfrom functools import partial\n"
    body = f"def probe(): pass\nprobe = {registration}"
    with pytest.raises(AssertionError, match="set_module_options"):
        _check_warp_module(ast.parse(imports + body), "probe.py")
    prefix = imports + 'wp.set_module_options({"fuse_fp": False, "enable_backward": False})\n'
    assert _check_warp_module(ast.parse(prefix + body), "probe.py")
    closure = "def build():\n    " + body.replace("\n", "\n    ")
    with pytest.raises(AssertionError, match="must use a unique module"):
        _check_warp_module(ast.parse(prefix + closure), "probe.py")


@pytest.mark.host
@pytest.mark.parametrize("registration", [
    "wp.kernel()(probe)",
    'wp.__dict__.get("kernel")()(probe)',
    "partial(wp.kernel, enable_backward=False)(probe, enable_backward=True)",
    "partial(K, enable_backward=True)(probe)",
    "partial(K, probe)(enable_backward=True)",
    "alias(enable_backward=True)(probe)",
    "alias(probe, **{'enable_backward': True})",
    "alias(module='unique')(probe)",
    "partial(alias, module='unique', module_options={'fuse_fp': True, 'enable_backward': False})(probe)",
])
def test_warp_registration_effective_options(registration: str) -> None:
    source = (
        'import warp as wp\nfrom functools import partial\n'
        'wp.set_module_options({"fuse_fp": False, "enable_backward": False})\n'
        'K = partial(wp.kernel, enable_backward=False)\nalias = K\n'
        f'def probe(): pass\nprobe = {registration}'
    )
    with pytest.raises(AssertionError, match="probe.py:"):
        _check_warp_module(ast.parse(source), "probe.py")


@pytest.mark.host
def test_warp_direct_registration_checks_scope() -> None:
    prefix = 'import warp as wp\nwp.set_module_options({"fuse_fp": False, "enable_backward": False})\n'
    source = "def probe(): pass\nprobe = wp.kernel(probe, enable_backward=False)"
    assert _check_warp_module(ast.parse(prefix + source), "probe.py")
    closure = "def build():\n    " + source.replace("\n", "\n    ")
    with pytest.raises(AssertionError, match="must use a unique module"):
        _check_warp_module(ast.parse(prefix + closure), "probe.py")
    lookup = 'import warp as wp\nregister = getattr(wp, "kernel")'
    assert not _check_warp_module(ast.parse(lookup), "probe.py")
    lookup = 'import warp as wp\nregister = wp.__dict__.get("kernel")'
    assert not _check_warp_module(ast.parse(lookup), "probe.py")
    scoped = 'def first():\n    import warp as w\ndef second(w):\n    w.kernel(probe)'
    assert not _check_warp_module(ast.parse(scoped), "probe.py")


@pytest.mark.host
@pytest.mark.parametrize("decorator", [
    "@wp.kernel(module=UNIQUE, enable_backward=False)",
    "k = wp.kernel(module=UNIQUE, enable_backward=False)\n@k",
])
def test_warp_constant_unique_module_requires_options(decorator: str) -> None:
    tree = ast.parse(
        'import warp as wp\nUNIQUE = "unique"\n'
        'wp.set_module_options({"fuse_fp": False, "enable_backward": False})\n'
        f"{decorator}\ndef probe(): pass"
    )
    with pytest.raises(AssertionError, match="explicit unique module options"):
        _check_warp_module(tree, "probe.py")


@pytest.mark.host
def test_warp_module_alias_rejects_missing_kernel_options() -> None:
    tree = ast.parse(
        "import warp as wp\nw = wp\n"
        'w.set_module_options({"fuse_fp": False, "enable_backward": False})\n'
        "@w.kernel()\ndef probe(): pass"
    )
    with pytest.raises(AssertionError, match="probe.py:4"):
        _check_warp_module(tree, "probe.py")


@pytest.mark.host
def test_warp_module_conventions() -> None:
    """Guard shared modules and the separate options of each unique module."""
    warp_modules: List[Path] = []
    for py in sorted(p for root in ("miniexp", "tests") for p in (REPO_ROOT / root).rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        rel = py.relative_to(REPO_ROOT).as_posix()
        if _check_warp_module(tree, rel):
            warp_modules.append(py)
    sources = [p for p in warp_modules if p.is_relative_to(REPO_ROOT / "miniexp")]
    assert len(sources) >= 14, f"Expected >= 14 Warp source modules, found {len(sources)}"


@pytest.mark.host
def test_warp_cache_denied_probe_falls_back_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An existing version directory may deny file creation even if mkdir succeeds."""
    import conftest

    version_dir = tmp_path / ".warp_cache" / conftest.wp.config.version
    version_dir.mkdir(parents=True)
    monkeypatch.setattr(conftest, "__file__", str(tmp_path / "tests" / "conftest.py"))
    monkeypatch.delenv("WARP_CACHE_PATH", raising=False)
    attempts: list[Path] = []

    def deny_probe(path: str | Path, *args: object, **kwargs: object) -> int:
        attempts.append(Path(path).parent)
        assert len(attempts) == 1, "cache probe retried after PermissionError"
        raise PermissionError("cache is read-only")

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", deny_probe)
        conftest._configure_warp_cache()
    assert attempts == [version_dir]
    assert "WARP_CACHE_PATH" not in os.environ


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("family", [
    "hex8", "tet4", "tet10", "penta6", "shell4", "qeph", "tri3", "truss", "beam", "spring4", "spring13",
])
def test_unique_element_modules(device: str, precision: str, family: str) -> None:
    """Load real specializations and verify that geometry and mass are shared."""
    import warp as wp

    from miniexp.elements._beam_kernels import _build_beam_kernels
    from miniexp.elements._hex8_kernels import _build_hex8_kernels
    from miniexp.elements._penta6_kernels import (
        build_penta6_kernels, make_penta6_geometry, penta6_reassemble_active_mass,
    )
    from miniexp.elements._shell4_kernels import _build_shell4_kernels
    from miniexp.elements._shell4_qeph_kernels import _build_shell4_qeph_kernels
    from miniexp.elements._tet4_kernels import _build_tet4_kernels
    from miniexp.elements._tet10_kernels import build_tet10_kernels, make_tet10_geometry
    from miniexp.elements._tri3_kernels import _build_tri3_kernels
    from miniexp.elements._truss_kernels import _build_truss_kernels
    from miniexp.elements._spring_kernels import _build_spring4_kernels, _build_spring13_kernels
    from miniexp.precision import get_precision

    factory = {
        "hex8": _build_hex8_kernels,
        "tet4": _build_tet4_kernels,
        "tet10": build_tet10_kernels,
        "penta6": build_penta6_kernels,
        "shell4": _build_shell4_kernels,
        "qeph": _build_shell4_qeph_kernels,
        "tri3": _build_tri3_kernels,
        "truss": _build_truss_kernels,
        "beam": _build_beam_kernels,
        "spring4": _build_spring4_kernels,
        "spring13": _build_spring13_kernels,
    }[family]
    prec = get_precision(precision)
    names = ("init_geom", "reassemble_active_mass", "internal_forces")
    if family == "spring4":
        linear = factory(prec, False)
        tabulated = factory(prec, True)
        for name in ("init_geom", "reassemble_active_mass"):
            assert linear[name] is tabulated[name], name
        assert linear["internal_forces"].module is not tabulated["internal_forces"].module
        kernels = {name: linear[name] for name in names}
        kernels["tabulated internal_forces"] = tabulated["internal_forces"]
    elif family in ("tet10", "penta6"):
        elastic = factory("law01_elastic", None, prec)
        kernels = {name: elastic[name] for name in names}
        assert factory("law01_elastic", None, prec) is elastic
        if family == "tet10":
            init, mass = make_tet10_geometry(prec)[-2:]
        else:
            init, mass = make_penta6_geometry(prec)[-1], penta6_reassemble_active_mass
        assert kernels["init_geom"] is init
        assert kernels["reassemble_active_mass"] is mass
        with pytest.raises(ValueError):
            factory("law02_johnson_cook", None, prec)
        with pytest.raises(ValueError):
            factory("law01_elastic", "fail_plastic_strain", prec)
    elif family == "spring13":
        spring = factory(prec)
        kernels = {name: spring[name] for name in names}
        assert all(factory(prec)[name] is kernel for name, kernel in kernels.items())
    else:
        args = (2, prec) if family == "tri3" else (prec,)
        elastic = factory("law01_elastic", None, *args)
        plastic = factory("law02_johnson_cook", "fail_plastic_strain", *args)
        for name in ("init_geom", "reassemble_active_mass"):
            assert elastic[name] is plastic[name], name
        assert elastic["internal_forces"].module is not plastic["internal_forces"].module
        kernels = {name: elastic[name] for name in names}
        kernels["plastic with failure internal_forces"] = plastic["internal_forces"]
    for name, kernel in kernels.items():
        wp.load_module(module=kernel.module, device=device)
        assert kernel.module.options["fuse_fp"] is False, name
        assert kernel.module.options["enable_backward"] is False, name
        assert kernel.options["enable_backward"] is False, name


@pytest.mark.host
@pytest.mark.parametrize("family", ["tet10", "penta6"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_solid_persistent_capacity(device: str, family: str, precision: str) -> None:
    """Account for each array and the planner's common solid parameter reserve."""
    import warp as wp

    from miniexp.precision import get_precision
    from miniexp.resources import _default_block_bytes

    if family == "tet10":
        corners = np.vstack((np.zeros(3), np.eye(3)))
        edges = [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]]
        xyz = np.vstack((corners, corners[edges].mean(axis=1)))
        prop = SolidProperty(1, isolid=1, itetra10=1000)
    else:
        base = np.vstack((np.zeros(3), np.eye(3)[:2]))
        xyz = np.vstack((base, base + [0., 0., 1.]))
        prop = SolidProperty(1, isolid=24)
    model = Model()
    model.add_material(ElasticMaterial(1, "test", 1., E=3., nu=.25))
    model.add_property(prop)
    model.add_part(Part(1, family, 1, 1))
    model.add_nodes(np.vstack((xyz, xyz + [2., 0., 0.])))
    model.add_elements(family, 1, np.arange(2*len(xyz)).reshape(2, -1))
    model.validate()
    block, = model.build_element_blocks()
    prec = get_precision(precision)
    handler = get_element_handler(family)
    state = handler.init_block(block, model.nodes, device, prec)
    actual = sum(a.capacity for key, a in vars(state).items()
                 if key != "_x0_init" and isinstance(a, wp.array))
    estimate = handler.estimate_block_bytes(block, prec)
    # ElementBlock.fixed_material_bytes reserves 31 + 6 scalar slots
    # for the largest padded solid material and failure structures.
    reserve = (31 + 6)*np.dtype(precision).itemsize
    unused = reserve - state.mat_params_arr.capacity - state.fail_params_arr.capacity
    assert unused >= 0
    assert actual + unused == estimate == _default_block_bytes(block, precision)


@pytest.mark.host
def test_manual_html_in_sync(tmp_path: Path) -> None:
    """Verify committed docs/manual.html matches fresh output of docs/build_manual.py."""
    script_path = REPO_ROOT / "docs" / "build_manual.py"
    spec = importlib.util.spec_from_file_location("build_manual_check", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    generated_path = mod.build_manual(tmp_path / "manual.html")
    generated = generated_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    committed = (REPO_ROOT / "docs" / "manual.html").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert generated == committed, "docs/manual.html is out of sync; run docs/build_manual.py"


@pytest.mark.host
def test_memory_estimator_fail_fast_and_parity(device: str) -> None:
    """Verify unknown law/failure raise KeyError and default estimator matches handlers."""
    import warp as wp

    from miniexp.model import (
        BeamProperty, CowperSymondsMaterial, SpringBeamProperty, SpringProperty,
        TabulatedPlasticMaterial, TrussProperty, ViscoelasticMaterial, ZerilliArmstrongMaterial,
    )
    from miniexp.model.entities import ElementBlock
    from miniexp.precision import get_precision
    from miniexp.resources import _default_block_bytes

    # Check actual persistent capacity, including alignment, auxiliary arrays,
    # and the union of tabulated knots. Geometry temporarily shares the nodal upload.
    for curved in (False, True):
        m = Model()
        m.add_nodes([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
        m.add_property(TrussProperty(1, area=.01))
        m.add_property(BeamProperty(2, area=.01, ixx=2e-5, iyy=1e-5, izz=1e-5))
        points = np.array([0., .1, .2])
        curve = (points, np.array([0., 2., 3.])) if curved else None
        m.add_property(SpringProperty(3, mass=1., k=2.))
        m.add_property(SpringProperty(4, mass=2., force_curve=curve))
        m.add_property(SpringBeamProperty(5, mass=2., inertia=.1))
        for pid in (3, 4, 5):
            m.add_part(Part(pid, "spring", None, pid))
            m.add_elements("spring", pid, [[0, 1], [1, 2]])
        if curved:
            for mat in (
                ElasticMaterial(1, "first", 1., E=100.),
                ElasticMaterial(2, "second", 2., E=200.),
                JohnsonCookMaterial(3, "jc", 1., E=100., A=2., eps_max=.2),
                CowperSymondsMaterial(4, "cs", 1., E=100., A=2., C=5., P=2.),
                ViscoelasticMaterial(5, "visco", 1., K_inf=100., G_inf=50.),
                ZerilliArmstrongMaterial(6, "za", 1., E=100., C0=2.),
                TabulatedPlasticMaterial(7, "tab", 1., E=100., curves=[
                    (rate, points, np.array([1., 2., 1.]) * rate) for rate in (1., 2.)
                ]),
            ):
                m.add_material(mat)
                for pid, family in ((1, "truss"), (2, "beam")):
                    if family == "beam" and not mat.supports_beam:
                        continue
                    part = 10 * mat.mat_id + pid
                    m.add_part(Part(part, family, mat.mat_id, pid))
                    m.add_elements(family, part, [[0, 1], [1, 2]])
            m.add_failure(JohnsonCookFailure(1, 4, D1=.5))
            assert {type(mat) for mat in m.materials.values()} == {
                cls for cls in _public_subclasses(Material) if cls.supports_truss or cls.supports_beam
            }
        m.validate()
        for block in m.build_element_blocks():
            handler = get_element_handler(block.elem_type)
            for precision in ("float32", "float64"):
                prec = get_precision(precision)
                state = handler.init_block(block, m.nodes, device, prec)
                actual = sum(a.capacity for key, a in vars(state).items()
                             if key != "_x0_init" and isinstance(a, wp.array))
                assert actual == handler.estimate_block_bytes(block, prec) == _default_block_bytes(
                    block, precision
                ), (block.elem_type, block.formulation, block.law_type, precision)

    def _make_block(
        elem_type: str,
        law_type: str,
        failure_type: Optional[str],
    ) -> ElementBlock:
        from miniexp.model import ShellProperty
        from miniexp.model.entities import ELEM_NODE_COUNTS
        npe = ELEM_NODE_COUNTS[elem_type]
        prop = SolidProperty(prop_id=1, name="s")
        if elem_type in ("shell4", "tri3"):
            prop = ShellProperty(1, thickness=0.01, n_ipts=7,
                                 ishell=formulation if elem_type == "shell4" else 1)
        return ElementBlock(
            elem_type=elem_type, formulation=formulation,
            law_type=law_type,
            failure_type=failure_type,
            conn=np.zeros((2, npe), dtype=np.int32),
            part_ids=np.ones(2, dtype=np.int32),
            mat_ids=np.ones(2, dtype=np.int32),
            prop_ids=np.ones(2, dtype=np.int32),
            materials={1: ElasticMaterial(mat_id=1, name="el", rho=7800.0, E=2e11, nu=0.3)},
            properties={1: prop},
            elem_ids=np.array([1, 2], dtype=np.int64),
            failures={},
        )

    for elem_type, formulation in (("shell4", 2), ("tri3", 24)):
        block = _make_block(elem_type, "law01_elastic", None)
        with pytest.raises(ValueError, match="formulation"):
            _default_block_bytes(block, "float64")
        with pytest.raises(ValueError, match="formulation"):
            get_element_handler(elem_type).estimate_block_bytes(block, get_precision("float64"))

    for elem_type, formulation in (("shell4", 24), ("tri3", 1)):
        block = _make_block(elem_type, "law01_elastic", None)
        block.properties[1].n_ipts = 1.9
        with pytest.raises(ValueError, match="n_ipts"):
            _default_block_bytes(block, "float64")
        with pytest.raises(ValueError, match="n_ipts"):
            get_element_handler(elem_type).estimate_block_bytes(block, get_precision("float64"))

    for elem_type, formulation in (("hex8", 0), ("tet4", 0), ("shell4", 1), ("shell4", 24), ("tri3", 2)):
        handler = get_element_handler(elem_type)
        for prec_name in ("float64", "float32"):
            prec = get_precision(prec_name)
            for fail_type in (None, "none", "fail_plastic_strain", "fail_johnson_cook"):
                for law_type in ("law01_elastic", "law34_viscoelastic", "law42_hyperelastic", "law70_foam"):
                    blk = _make_block(elem_type, law_type, fail_type)
                    if law_type == "law42_hyperelastic":
                        from miniexp.model import HyperelasticMaterial
                        blk.materials = {
                            1: HyperelasticMaterial(
                                1, "ogden", 1000.0, nu=0.45,
                                ogden_terms=[(4e5, 2.0), (-1e5, -2.0)],
                            )
                        }
                    elif law_type == "law70_foam":
                        from miniexp.model import TabulatedFoamMaterial
                        blk.materials = {
                            1: TabulatedFoamMaterial(
                                1, "f", 100.0, E0=1e6, nu=0.0,
                                load_curve=(np.array([0.0, 0.5]), np.array([0.0, 1e5])),
                                unload_curve=(np.array([0.0, 0.5]), np.array([0.0, 5e4])),
                            )
                        }
                    assert _default_block_bytes(blk, prec_name) == handler.estimate_block_bytes(blk, prec)

        bad_law = _make_block(elem_type, "law99_unknown", None)
        with pytest.raises(KeyError, match="law99_unknown"):
            _default_block_bytes(bad_law, "float64")
        with pytest.raises(KeyError, match="law99_unknown"):
            handler.estimate_block_bytes(bad_law, get_precision("float64"))

        bad_fail = _make_block(elem_type, "law01_elastic", "fail_unknown")
        with pytest.raises(KeyError, match="fail_unknown"):
            _default_block_bytes(bad_fail, "float64")
        with pytest.raises(KeyError, match="fail_unknown"):
            handler.estimate_block_bytes(bad_fail, get_precision("float64"))


@pytest.mark.host
@pytest.mark.parametrize("changes", [
    {"yield_stress": None}, {"hardening_modulus": None},
    {"n_plastic_state": 0}, {"n_plastic_state": 2}, {"n_state": 2},
    {"n_plastic_state": 0, "hardening_modulus": None},
    {"param_struct": object},  # Missing rate_mode.
])
def test_beam_rejects_incomplete_plastic_spec(monkeypatch: pytest.MonkeyPatch, changes: dict) -> None:
    from miniexp.elements import _beam_kernels as beam
    from miniexp.precision import get_precision

    prec = get_precision("float64")
    spec, update, sound = beam.make_material_dispatch("law02_johnson_cook", prec)
    monkeypatch.setattr(beam, "make_material_dispatch", lambda *_: (replace(spec, **changes), update, sound))
    with pytest.raises(ValueError, match="Beam plasticity"):
        beam._build_beam_kernels("synthetic", None, prec)


def _material_law_type(cls: type) -> str:
    """Read the IR identity without inventing valid parameters for every law."""
    tree = ast.parse(dedent(inspect.getsource(cls.__post_init__)))
    ids = [
        node.value.value for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and any(ast.unparse(t) == "self.law_type" for t in node.targets)
        and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
    ]
    assert len(ids) == 1, f"Cannot identify a unique law_type for {cls.__name__}: {ids}"
    return ids[0]


@pytest.mark.host
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_state_col_tables_match_registries(precision: str) -> None:
    """Verify IR state-column tables and shell capabilities match the Warp specs."""
    from miniexp.materials import MATERIAL_FACTORIES, get_material_spec
    from miniexp.materials.failure import FAILURE_FACTORIES, get_failure_spec
    from miniexp.model.materials import (
        FAILURE_ALLOWED_LAWS, FAILURE_REQUIRED_PLASTIC_COLS, FAILURE_STATE_COLS,
        LAW_PLASTIC_STATE_COLS, LAW_STATE_COLS, _validate_failure_state_cols, resolve_state_cols,
    )
    from miniexp.model.shell_materials import PLANE_STRESS_LAWS
    from miniexp.precision import get_precision

    prec = get_precision(precision)
    specs = {law: get_material_spec(law, prec) for law in MATERIAL_FACTORIES}
    assert set(LAW_STATE_COLS) == set(MATERIAL_FACTORIES)
    assert set(LAW_PLASTIC_STATE_COLS) == set(MATERIAL_FACTORIES)
    for law_type, spec in specs.items():
        assert spec.law_type == law_type
        assert spec.n_state == LAW_STATE_COLS[law_type]
        assert spec.n_plastic_state == LAW_PLASTIC_STATE_COLS[law_type]
        assert 0 <= LAW_PLASTIC_STATE_COLS[law_type] <= LAW_STATE_COLS[law_type]

    assert PLANE_STRESS_LAWS == {law for law, spec in specs.items() if spec.is_plane_stress}
    laws = {cls: _material_law_type(cls) for cls in _public_subclasses(Material)}
    assert set(laws.values()) == set(specs)
    for cls, law_type in laws.items():
        spec = specs[law_type]
        assert cls.is_plane_stress == spec.is_plane_stress, cls.__name__
        assert cls.has_membrane_viscosity == spec.has_membrane_viscosity, cls.__name__
        assert cls.supports_heph == spec.supports_heph, cls.__name__
        assert cls.supports_tet10 == spec.supports_tet10, cls.__name__
        assert cls.supports_penta6 == spec.supports_penta6, cls.__name__
        if cls.supports_tet10 or cls.supports_penta6:
            assert spec.n_state == 0
        if cls.supports_heph or cls.supports_penta6:
            assert hasattr(spec.param_struct(), "nu")
        assert cls.supports_variable_thickness == (spec.bt_thickness_index is not None), cls.__name__
        if cls.supports_truss or cls.supports_beam:
            assert spec.young_modulus is not None
        if cls.supports_truss:
            assert spec.uniaxial_update is not None
        if cls.supports_beam and spec.n_plastic_state:
            assert spec.yield_stress and spec.hardening_modulus and spec.n_plastic_state >= 3
            assert hasattr(spec.param_struct(), "rate_mode")

    assert set(FAILURE_STATE_COLS) == set(FAILURE_FACTORIES)
    assert set(FAILURE_REQUIRED_PLASTIC_COLS) == set(FAILURE_FACTORIES) - {"none"}
    assert FAILURE_REQUIRED_PLASTIC_COLS == {
        "fail_plastic_strain": 1, "fail_johnson_cook": 3, "fail_composite": 0,
        "fail_honeycomb": 0,
    }
    assert FAILURE_ALLOWED_LAWS == {
        "fail_composite": frozenset({"law25_composite"}),
        "fail_honeycomb": frozenset({"law28"}),
    }
    assert resolve_state_cols("law28", "fail_honeycomb") == (12, 1)
    for law, cols in LAW_PLASTIC_STATE_COLS.items():
        valid = {"none"}
        if law == "law25_composite":
            valid.add("fail_composite")
        if law == "law28":
            valid.add("fail_honeycomb")
        if cols >= 1:
            valid.add("fail_plastic_strain")
        if cols >= 3:
            valid.add("fail_johnson_cook")
        for failure in FAILURE_FACTORIES:
            if failure in valid:
                _validate_failure_state_cols(law, cols, failure)
            else:
                with pytest.raises(ValueError, match=failure):
                    _validate_failure_state_cols(law, cols, failure)
    # Registered laws currently expose either zero or three plastic columns.
    for cols in (1, 2):
        _validate_failure_state_cols("law02_johnson_cook", cols, "fail_plastic_strain")
        with pytest.raises(ValueError, match="fail_johnson_cook"):
            _validate_failure_state_cols("law02_johnson_cook", cols, "fail_johnson_cook")
    for fail_type in FAILURE_FACTORIES:
        spec = get_failure_spec(fail_type, prec)
        assert spec.fail_type == fail_type
        assert spec.n_fail_state == FAILURE_STATE_COLS[fail_type]


@pytest.mark.host
@pytest.mark.parametrize("bad", [2**32, -2**32, np.uint64(2**64 - 1), True, 0.5])
def test_model_rejects_indices_before_int32_cast(bad) -> None:
    m = Model()
    indices = np.asarray([bad])
    with pytest.raises(ValueError, match="int32|integer"):
        m.add_elements("tri3", 1, np.full((1, 3), bad, dtype=indices.dtype))
    for add in (m.add_bc, m.add_load, m.add_inivel):
        with pytest.raises(ValueError, match="int32|integer"):
            add(indices)
    with pytest.raises(ValueError, match="int32|integer"):
        m.add_point_mass(indices, 1.)
    with pytest.raises(ValueError, match="int32|integer"):
        m.add_rwall((0., 0., 0.), (0., 0., 1.), node_indices=indices)


@pytest.mark.host
@pytest.mark.parametrize("name", ["D1", "D2", "D3", "D4", "eps0_dot", "eps_f_min"])
@pytest.mark.parametrize("bad", [1e-50, 1e50])
def test_johnson_failure_device_precision(name: str, bad: float) -> None:
    from miniexp.materials.failure import get_failure_spec
    from miniexp.precision import get_precision

    failure = JohnsonCookFailure(1, 1, D1=.5, D4=.1)
    setattr(failure, name, -bad if name == "D3" else bad)
    failure.validate()
    with pytest.raises(ValueError, match=f"{name}.*float32"):
        get_failure_spec(failure.fail_type, get_precision("float32")).pack_params(failure)
    packed = get_failure_spec(failure.fail_type, get_precision("float64")).pack_params(failure)
    assert getattr(packed, name) == getattr(failure, name)


@pytest.mark.host
@pytest.mark.parametrize("family", ["shell4", "tri3"])
def test_direct_hill_handler_rejects_incompatible_rate_and_section(family: str) -> None:
    from miniexp.model import HillMaterial, ShellProperty
    from miniexp.precision import get_precision

    model = Model()
    handler = get_element_handler(family)
    model.add_nodes(np.zeros((handler.nodes_per_elem, 3)))
    model.add_material(HillMaterial(1, "sheet", 2700., 70e9, .3, 2e8, .01, .25))
    model.add_property(ShellProperty(1, thickness=.01))
    model.add_part(Part(1, "part", 1, 1))
    model.add_failure(JohnsonCookFailure(1, 1, D1=.5))
    model.add_elements(family, 1, [list(range(handler.nodes_per_elem))])
    block, = model.build_element_blocks()
    block.failures[1].D4 = .1
    with pytest.raises(ValueError, match="Rate-dependent"):
        handler.init_block(block, model.nodes, "cpu", get_precision("float64"))
    block.failures[1].D4 = 0.
    block.properties[1].dm = .05
    with pytest.raises(ValueError, match="viscosity"):
        handler.init_block(block, model.nodes, "cpu", get_precision("float64"))


@pytest.mark.host
def test_failure_rate_capability_and_eps_max_conversion() -> None:
    from miniexp.model import HillMaterial, HillTabMaterial, TabulatedPlasticMaterial

    hill = HillMaterial(1, "sheet", 2700., 70e9, .3, 2e8, .01, .25)
    failure = JohnsonCookFailure(1, 1, D1=.5)
    hill.validate_with_failure(failure)
    failure.D4 = .1
    with pytest.raises(ValueError, match="Rate-dependent.*law32"):
        hill.validate_with_failure(failure)
    curves = [(0., np.array([0., .5]), np.array([1e8, 2e8]))]
    softening = TabulatedPlasticMaterial(1, "softening", 7800., eps_max="0.25",
                                          curves=[(0., np.array([0., .5]), np.array([2e8, 1e8]))])
    assert softening.resolve_failure(None).eps_p_max == .25
    tab = HillTabMaterial(1, "tab", 2700., 70e9, .3, curves)
    tab.validate_with_failure(failure)
    for mat in (JohnsonCookMaterial(1, "jc", 7800.), tab,
                TabulatedPlasticMaterial(1, "tab", 7800., curves=curves)):
        mat.eps_max = "0"
        mat.validate()
        assert mat.resolve_failure(None) is None
        mat.eps_max = "0.25"
        mat.validate()
        assert mat.resolve_failure(None).eps_p_max == .25
        with pytest.raises(ValueError, match="eps_max"):
            mat.validate_with_failure(failure)
        with pytest.raises(ValueError, match="eps_max"):
            mat.resolve_failure(failure)
        for bad in (None, True, "bad", "nan", -1., float("inf"), "1e-999", "-1e-999",
                    np.array(True), np.array([.25])):
            mat.eps_max = bad
            with pytest.raises(ValueError, match="eps_max"):
                mat.validate()
            with pytest.raises(ValueError, match="eps_max"):
                mat.resolve_failure(None)


def _single_element(family: str, mat: Material) -> Model:
    from miniexp.model import BeamProperty, ShellProperty, TrussProperty

    model = Model()
    nodes = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
             [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
    npe = get_element_handler(family).nodes_per_elem
    model.add_nodes([nodes[i] for i in (0, 1, 3, 4)] if family == "tet4" else nodes[:npe])
    model.add_material(mat)
    if family == "beam":
        model.add_property(BeamProperty(1, area=1., ixx=2., iyy=1., izz=1.))
    elif family == "truss":
        model.add_property(TrussProperty(1, area=1.))
    elif family in ("shell4", "tri3"):
        model.add_property(ShellProperty(1, thickness=.01))
    else:
        model.add_property(SolidProperty(1))
    model.add_part(Part(1, "part", 1, 1))
    model.add_elements(family, 1, [list(range(npe))])
    model.output = OutputRequest(t_end=1e-7, max_cycles=1)
    return model


@pytest.mark.host
@pytest.mark.parametrize("family", ["hex8", "tet4", "shell4", "tri3", "truss", "beam"])
@pytest.mark.parametrize("mid", [0, -1])
def test_direct_handler_rejects_nonpositive_material_id(family: str, mid: int) -> None:
    from miniexp.precision import get_precision

    model = _single_element(family, ElasticMaterial(1, "el", 7800., E=2e11))
    block, = model.build_element_blocks()
    block.mat_ids = [mid]
    block.materials = {mid: replace(block.materials[1], mat_id=mid)}
    with pytest.raises(ValueError, match="mat_ids.*positive"):
        get_element_handler(family).init_block(block, model.nodes, "cpu", get_precision("float64"))


@pytest.mark.host
def test_beam_handler_rejects_plastic_law_declared_elastic(monkeypatch: pytest.MonkeyPatch) -> None:
    from miniexp.elements import _beam_kernels, beam
    from miniexp.precision import get_precision

    prec = get_precision("float64")
    model = _single_element("beam", JohnsonCookMaterial(1, "jc", 7800., E=2e11, A=2e8))
    model.add_failure(JohnsonCookFailure(1, 1, D1=.5))
    block, = model.build_element_blocks()
    spec, update, sound = _beam_kernels.make_material_dispatch(block.law_type, prec)
    broken = replace(spec, yield_stress=None, hardening_modulus=None, n_plastic_state=0)
    monkeypatch.setattr(_beam_kernels, "make_material_dispatch", lambda *_: (broken, update, sound))
    # Bypass the cache without leaving a malformed specialization in it.
    monkeypatch.setattr(beam, "_build_beam_kernels", _beam_kernels._build_beam_kernels.__wrapped__)
    with pytest.raises(ValueError, match="plastic state columns"):
        get_element_handler("beam").init_block(block, model.nodes, "cpu", prec)


def _implicit_failure_cases() -> Iterator[tuple[str, Material]]:
    from miniexp.model import HillTabMaterial, TabulatedPlasticMaterial

    for family in ("hex8", "tet4", "shell4", "tri3"):
        yield family, JohnsonCookMaterial(1, "jc", 7800., E=2e11, A=2e8, eps_max=.25)
        yield family, TabulatedPlasticMaterial(
            1, "tab", 7800., E=2e11, curves=[(0., np.array([0., .125]), np.array([2e8, 1e8]))],
        )
        if family in ("shell4", "tri3"):
            yield family, HillTabMaterial(
                1, "hill", 7800., 2e11, .3, [(0., np.array([0., .25]), np.array([2e8, 0.]))],
            )


@pytest.mark.host
def test_explicit_failure_conflicts_at_build_and_pack() -> None:
    from miniexp.model import PlasticStrainFailure
    from miniexp.precision import get_precision

    for family, mat in _implicit_failure_cases():
        model = _single_element(family, mat)
        block, = model.build_element_blocks()
        assert block.failures[1] == PlasticStrainFailure(-1, 1, .25)
        model.add_failure(PlasticStrainFailure(1, 1, .75))
        with pytest.raises(ValueError, match="explicit failure"):
            model.build_element_blocks()
        for fid, threshold in ((1, .75), (-1, .75), (1, .25)):
            block.failures[1] = PlasticStrainFailure(fid, 1, threshold)
            with pytest.raises(ValueError, match="explicit failure"):
                get_element_handler(family).init_block(block, model.nodes, "cpu", get_precision("float64"))


def test_implicit_failures_pack_and_run() -> None:
    from miniexp import STATUS_OK

    for family, mat in _implicit_failure_cases():
        model = _single_element(family, mat)
        result = Solver(model, SolverConfig(device="cpu", precision="float64")).run()
        assert result.status_code == STATUS_OK and result.cycles == 1, (family, mat.law_type)
        np.testing.assert_array_equal(result.cell_fields["damage"], [0.])


@pytest.mark.host
@pytest.mark.parametrize("family", ["hex8", "tet4", "shell4", "tri3"])
def test_handlers_reject_unused_orientations(family: str) -> None:
    from miniexp.precision import get_precision

    model = _single_element(family, ElasticMaterial(1, "el", 7800., E=2e11))
    model.element_meshes[0].orientations = np.array([[0., 1., 0.]])
    block, = model.build_element_blocks()
    with pytest.raises(ValueError, match="orientations"):
        get_element_handler(family).init_block(block, model.nodes, "cpu", get_precision("float64"))


@pytest.mark.host
@pytest.mark.parametrize("family", ["hex8", "tet4", "shell4", "tri3"])
def test_direct_handler_checks_connectivity(family: str) -> None:
    from miniexp.precision import get_precision

    handler = get_element_handler(family)
    model = _single_element(family, ElasticMaterial(1, "el", 7800., E=2e11))
    block, = model.build_element_blocks()
    conn = block.conn.astype(np.int64)
    for bad in (conn + 2**32, conn + .9, conn.astype(bool), conn - 1, conn + 1, conn.ravel(), conn[:, :-1]):
        block.conn = bad
        with pytest.raises(ValueError, match="ElementBlock.conn"):
            handler.init_block(block, model.nodes, "cpu", get_precision("float64"))


@pytest.mark.host
def test_device_int32_rejects_narrowing() -> None:
    from miniexp.elements._common import to_int32_device

    for bad in ([0., 1.], [False], [0, True], [2**31], [-2**31 - 1], [np.uint64(2**64 - 1)]):
        with pytest.raises(ValueError, match="integer|int32"):
            to_int32_device(bad, "cpu")


def test_material_aux_bytes_estimate_covers_packed_buffers(device: str) -> None:
    """Include both the floating payload and int32 metadata in the table estimate."""
    from miniexp.materials import get_material_spec
    from miniexp.model import HyperelasticMaterial, TabulatedFoamMaterial, TabulatedPlasticMaterial
    from miniexp.model.materials import estimate_material_table_bytes
    from miniexp.precision import get_precision

    mats = [
        TabulatedPlasticMaterial(
            1, "dense", 7800., E=2e11,
            curves=[(0., np.linspace(0., 1., 1000), np.linspace(3e8, 4e8, 1000))],
        ),
        TabulatedPlasticMaterial(
            1, "extrapolated", 7800., E=2e11,
            curves=[(rate, np.array([.2, .3, .4]) * rate, np.array([1e8, 3e8, 2e8]))
                    for rate in (1., 10.)],
        ),
        TabulatedPlasticMaterial(
            1, "t36", 7800.0, E=2e11, nu=0.3,
            curves=[
                (1.0, np.array([0.0, 0.1, 0.2]), np.array([3e8, 4e8, 5e8])),
                (10.0, np.array([0.0, 0.15, 0.3]), np.array([3.5e8, 4.5e8, 5.5e8])),
            ],
        ),
        TabulatedFoamMaterial(
            1, "f70", 100.0, E0=1e6, nu=0.1,
            load_curve=(np.array([0.0, 0.2, 0.5]), np.array([0.0, 1e5, 3e5])),
            unload_curve=(np.array([0.0, 0.2, 0.5]), np.array([0.0, 5e4, 2e5])),
        ),
        HyperelasticMaterial(
            1, "h42", 1000.0, nu=0.45,
            ogden_terms=[(4e5, 2.0), (-1e5, -2.0), (5e4, 4.0)],
        ),
    ]
    for prec_name, fsize in (("float64", 8), ("float32", 4)):
        prec = get_precision(prec_name)
        for mat in mats:
            spec = get_material_spec(mat.law_type, prec)
            assert spec.pack_block_params is not None
            _arr, aux_f, aux_i = spec.pack_block_params([mat], device, prec)
            est = estimate_material_table_bytes({1: mat}, fsize)
            actual = aux_f.capacity + aux_i.capacity
            assert est >= actual, f"{mat.law_type}/{prec_name}: est={est} < actual={actual}"


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_persistent_block_and_wall_estimates(device: str, precision: str) -> None:
    """Compare both planning paths with every supported law/family allocation."""
    import warp as wp

    from miniexp.contact.rwall import RigidWallHandler
    from miniexp.materials import MATERIAL_FACTORIES, get_material_spec
    from miniexp.model import (
        HoneycombFailure, HoneycombMaterial,
        CompositeFailure, CowperSymondsMaterial, HyperelasticMaterial, ShellPly, ShellProperty,
        TabulatedFoamMaterial, TabulatedPlasticMaterial, ViscoelasticMaterial, ZerilliArmstrongMaterial,
    )
    from miniexp.precision import get_precision
    from miniexp.resources import _default_block_bytes
    from test_m7_composite import _material
    from test_m7_hill import _coupon

    prec = get_precision(precision)
    mats = [
        ElasticMaterial(1, "el", 7800., E=2e11),
        JohnsonCookMaterial(1, "jc", 7800., E=2e11, A=2e8),
        ZerilliArmstrongMaterial(1, "za", 7800., E=2e11, C0=2e8),
        _material(failure=CompositeFailure(1, 1, wp_max=1.e6)),
        HoneycombMaterial(1, "core", 100., E=1.e6, cap=1.e4),
        _coupon(32),
        ViscoelasticMaterial(1, "visco", 1000., K_inf=1e9, G_inf=1e8),
        TabulatedPlasticMaterial(1, "tab", 7800., E=2e11,
                                 curves=[(0., np.linspace(0., 1., 1000), np.linspace(3e8, 4e8, 1000))]),
        HyperelasticMaterial.from_neo_hookean(1, 1000., 1e6),
        _coupon(43),
        CowperSymondsMaterial(1, "cs", 7800., E=2e11, A=2e8, C=5000., P=5.),
        TabulatedFoamMaterial(1, "foam", 100., E0=1e6,
                              load_curve=(np.array([0., .5]), np.array([0., 1e5]))),
    ]
    assert {mat.law_type for mat in mats} == set(MATERIAL_FACTORIES)
    for mat in mats:
        spec = get_material_spec(mat.law_type, prec)
        for family in ("hex8", "tet4", "shell4", "tri3"):
            shell = family in ("shell4", "tri3")
            if (shell and spec.needs_kinematics) or (not shell and spec.is_plane_stress):
                continue
            if mat.requires_aligned_orthotropic and family != "hex8":
                continue
            handler = get_element_handler(family)
            model = Model()
            if mat.requires_aligned_orthotropic:
                model.add_nodes([(x, y, z) for z in (0, 1)
                                 for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))])
            else:
                model.add_nodes(np.zeros((handler.nodes_per_elem, 3)))
            model.add_material(mat)
            if mat.requires_aligned_orthotropic:
                model.add_failure(HoneycombFailure(1, 1, limits=(.01,) * 6))
            if spec.n_plastic_state:
                model.add_failure(JohnsonCookFailure(1, 1, D1=.5))
            plies = (ShellPly(0., .01),) if mat.requires_layered_shell else ()
            if mat.requires_aligned_orthotropic:
                model.add_property(SolidProperty(1, isolid=1, aligned_orthotropic=True))
            else:
                model.add_property(ShellProperty(1, thickness=.01, n_ipts=1, plies=plies)
                                   if shell else SolidProperty(1))
            model.add_part(Part(1, "part", 1, 1))
            model.add_elements(family, 1, [list(range(handler.nodes_per_elem))])
            block, = model.build_element_blocks()
            state = handler.init_block(block, model.nodes, device, prec)
            # The shared reference coordinate upload is budgeted once in temp_init_bytes.
            actual = sum(a.capacity for k, a in vars(state).items()
                         if isinstance(a, wp.array) and k != "_x0_init")
            estimate = handler.estimate_block_bytes(block, prec)
            assert estimate == _default_block_bytes(block, precision)
            assert estimate >= actual, (family, mat.law_type, estimate, actual)

    model = Model()
    model.add_nodes(np.zeros((3, 3)))
    model.add_rwall((0., 0., 0.), (0., 0., 1.))
    wall = RigidWallHandler(model.rigid_walls[0], model.num_nodes, device, prec)
    actual = sum(a.capacity for a in vars(wall).values() if isinstance(a, wp.array))
    assert actual == estimate_model_memory(model, [], precision).contact_bytes == 3 * 4 + 48


@pytest.mark.host
def test_element_registry_import_failure_does_not_stick(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _LOADED_DEFAULTS stays False if default handler loading fails mid-way.

    By design (fail-fast), subsequent lookups retry loading until all default
    handlers succeed cleanly.
    """
    import builtins
    import miniexp.elements as elems

    saved_handlers = dict(elems._ELEMENT_HANDLERS)
    saved_loaded = elems._LOADED_DEFAULTS
    real_import = builtins.__import__

    def _failing_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "miniexp.elements.tet4":
            raise RuntimeError("simulated tet4 import failure")
        return real_import(name, globals, locals, fromlist, level)

    try:
        elems._ELEMENT_HANDLERS.clear()
        elems._LOADED_DEFAULTS = False
        monkeypatch.setattr(builtins, "__import__", _failing_import)
        with pytest.raises(RuntimeError, match="simulated tet4 import failure"):
            elems.get_element_handler("tet4")
        assert elems._LOADED_DEFAULTS is False

        monkeypatch.setattr(builtins, "__import__", real_import)
        assert elems.get_element_handler("tet4").elem_type == "tet4"
        assert elems.get_element_handler("hex8").elem_type == "hex8"
        assert elems._LOADED_DEFAULTS is True
    finally:
        elems._ELEMENT_HANDLERS.clear()
        elems._ELEMENT_HANDLERS.update(saved_handlers)
        elems._LOADED_DEFAULTS = saved_loaded
