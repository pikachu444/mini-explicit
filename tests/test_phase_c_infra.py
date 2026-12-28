# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase C infrastructure tests: layering, Warp-free pre-check, resources, and commercial units."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import replace
from graphlib import TopologicalSorter
import importlib.util
import inspect
import os
from pathlib import Path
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
        flags, modules = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "typing":
                flags.update(a.asname or a.name for a in node.names if a.name == "TYPE_CHECKING")
            if isinstance(node, ast.Import):
                modules.update(a.asname or a.name for a in node.names if a.name == "typing")
        for node in ast.walk(tree):
            if not isinstance(node, ast.If):
                continue
            test = node.test
            if ((isinstance(test, ast.Name) and test.id in flags)
                    or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
                        and isinstance(test.value, ast.Name) and test.value.id in modules)):
                node.body.clear()  # The else branch is still a runtime dependency.
    return [module for _, module in _import_edges(tree, package)]


def _import_edges(tree: ast.Module, package: str) -> Iterator[tuple[ast.AST, str]]:
    """Keep the import site for checks that depend on where a dependency is loaded."""
    strings = _constant_strings(tree)
    loaders = _aliases(tree, {"import_module", "__import__"}, direct=True, constants=strings)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield node, f"{module}.{alias.name}"
        elif isinstance(node, ast.Call) and _referenced_name(node.func, strings) in loaders:
            target = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords if kw.arg == "name"), None
            )
            # Internal edges must be explicit, including lazy imports inside functions.
            module = _string_value(target, strings)
            assert module and module.split(".")[0] not in {"", "miniexp"}, (
                f"{package}:{node.lineno} dynamic import {ast.unparse(node)}"
            )
            yield node, module


def _public_subclasses(base: type) -> set[type]:
    """Private intermediate classes may have public descendants."""
    classes = set()
    for cls in base.__subclasses__():
        if not cls.__name__.startswith("_"):
            classes.add(cls)
        classes.update(_public_subclasses(cls))
    return classes


def _without_docstrings(path: Path) -> ast.Module:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                del node.body[0]
    return tree


def _referenced_name(node: ast.AST, constants: dict[str, str] | None = None) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.alias):
        return node.name.rsplit(".", 1)[-1]
    if isinstance(node, ast.Call) and _referenced_name(node.func) == "getattr" and len(node.args) >= 2:
        return _string_value(node.args[1], constants or {})
    return None


def _bindings(target: ast.expr, value: ast.expr) -> Iterator[tuple[str, ast.expr]]:
    if isinstance(target, ast.Name):
        yield target.id, value
    elif (isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List))
          and len(target.elts) == len(value.elts)):
        for left, right in zip(target.elts, value.elts, strict=True):
            yield from _bindings(left, right)


def _assignments(tree: ast.Module) -> Iterator[tuple[str, ast.expr]]:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                yield from _bindings(target, node.value)


def _string_value(node: ast.expr | None, strings: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return strings.get(node.id) if isinstance(node, ast.Name) else None


def _constant_strings(tree: ast.Module) -> dict[str, str]:
    strings: dict[str, str] = {}
    assignments = list(_assignments(tree))
    # A first assignment is not proof of the runtime value after a rebind.
    writes = Counter(n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    while True:
        before = len(strings)
        for name, value in assignments:
            literal = _string_value(value, strings)
            if literal is not None and writes[name] == 1:
                strings.setdefault(name, literal)
        if len(strings) == before:
            return strings


def _aliases(
    tree: ast.Module, names: set[str], *, strings: bool = False, direct: bool = False,
    constants: dict[str, str] | None = None,
) -> set[str]:
    """Resolve simple assignments, including collections and destructuring, to a fixed point."""
    aliases = names.copy()
    bindings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.alias) and node.asname and _referenced_name(node) in names:
            aliases.add(node.asname)
        elif isinstance(node, ast.MatchClass):
            for field, pattern in zip(node.kwd_attrs, node.kwd_patterns, strict=True):
                if isinstance(pattern, ast.MatchAs) and pattern.name:
                    bindings.append((pattern.name, {field}))
    for name, value in _assignments(tree):
        if strings and _has_string(value):
            aliases.add(name)
        refs = (value,) if direct else ast.walk(value)
        bindings.append((name, {_referenced_name(ref, constants) for ref in refs}))
    while True:
        before = len(aliases)
        for name, refs in bindings:
            if refs & aliases:
                aliases.add(name)
        if len(aliases) == before:
            return aliases


def _has_string(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Constant) and isinstance(n.value, str) for n in ast.walk(node))


def _references(node: ast.AST, names: set[str]) -> bool:
    return any(_referenced_name(n) in names for n in ast.walk(node))


def _check_class_dispatch(tree: ast.Module, names: set[str], path: Path) -> None:
    checks = _aliases(tree, {"isinstance"})
    classes = _aliases(tree, names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _referenced_name(node.func) in checks and len(node.args) == 2:
            assert not _references(node.args[1], classes), f"{path}:{node.lineno} {ast.unparse(node)}"


def _check_id_dispatch(tree: ast.Module, path: Path) -> None:
    fields = {"law_type", "fail_type", "failure_type", "prop_type"}
    ids = _aliases(tree, fields)
    property_ids = _aliases(tree, {"prop_type"})
    literals = _aliases(tree, set(), strings=True)
    constructors = _aliases(tree, {"dict"}, direct=True)

    def string_keys(table: ast.expr, *, update: bool = False) -> bool:
        if isinstance(table, ast.Dict):
            return any(_has_string(k) or _references(k, literals) for k in table.keys if k)
        if isinstance(table, ast.Call) and (update or _referenced_name(table.func) in constructors):
            args = [*table.args, *(kw.value for kw in table.keywords if kw.arg is None)]
            return any(kw.arg is not None for kw in table.keywords) or any(
                _has_string(arg) or _references(arg, literals) for arg in args
            )
        return False

    assignments = list(_assignments(tree))
    keyed = {name for name, value in assignments if string_keys(value)}
    strings = _constant_strings(tree)
    for node in ast.walk(tree):
        name = None
        if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store)
                and (_has_string(node.slice) or _string_value(node.slice, strings) is not None)):
            name = _referenced_name(node.value)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "update" and string_keys(node, update=True)):
            name = _referenced_name(node.func.value)
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.BitOr) and string_keys(node.value):
            name = _referenced_name(node.target)
        if name:
            keyed.add(name)
    maps = _aliases(tree, keyed)

    def lookup_table(expr: ast.expr) -> ast.expr | None:
        if isinstance(expr, ast.Attribute) and expr.attr in {"get", "__getitem__"}:
            return expr.value
        return None

    bound = [(name, table) for name, value in assignments if (table := lookup_table(value)) is not None]
    methods = _aliases(tree, {name for name, _ in bound}, direct=True)
    keyed_methods = _aliases(tree, {
        name for name, table in bound if string_keys(table) or _references(table, maps)
    }, direct=True)

    def dispatch(table: ast.expr, key: ast.expr) -> bool:
        return _references(key, property_ids) or (
            (string_keys(table) or _references(table, maps)) and _references(key, ids)
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and dispatch(node.value, node.slice):
            raise AssertionError(f"{path}:{node.lineno} {ast.unparse(node)}")
        if isinstance(node, ast.Call):
            table = lookup_table(node.func)
            if node.args and (
                (table is not None and dispatch(table, node.args[0]))
                or (_referenced_name(node.func) in methods and _references(node.args[0], property_ids))
                or (_referenced_name(node.func) in keyed_methods and _references(node.args[0], ids))
            ):
                raise AssertionError(f"{path}:{node.lineno} {ast.unparse(node)}")
            if _referenced_name(node.func) == "getattr" and len(node.args) >= 2:
                key = node.args[1]
                if _references(key, ids) or (isinstance(key, ast.Constant) and key.value in fields):
                    raise AssertionError(f"{path}:{node.lineno} {ast.unparse(node)}")
            if (isinstance(node.func, ast.Attribute) and node.func.attr in {"startswith", "endswith"}
                    and _references(node, ids)):
                raise AssertionError(f"{path}:{node.lineno} {ast.unparse(node)}")
        elif isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            for left, right in zip(operands, operands[1:]):
                for key, other in ((left, right), (right, left)):
                    if _references(key, ids):
                        assert not (_has_string(other) or _references(other, literals)), (
                            f"{path}:{node.lineno} {ast.unparse(node)}"
                        )
        elif isinstance(node, ast.MatchClass):
            for field, pattern in zip(node.kwd_attrs, node.kwd_patterns, strict=True):
                if field in fields:
                    assert not _has_string(pattern), f"{path}:{node.lineno} literal case for {field}"
        elif isinstance(node, ast.Match) and _references(node.subject, ids):
            for case in node.cases:
                for pattern in ast.walk(case.pattern):
                    if isinstance(pattern, ast.MatchValue):
                        assert not _has_string(pattern.value), f"{path}:{pattern.lineno} literal case"


@pytest.mark.host
@pytest.mark.parametrize("source", [
    'kind = block.failure_type\nif kind == "none": pass',
    'if (kind := block.failure_type) and kind == "none": pass',
    'mapping = dict(none=fn)\nmapping.get(block.failure_type)',
    'make = dict\ntable = make(law01_elastic=cb)\ntable.get(mat.law_type)',
    'table = {}\ntable["none"] = cb\ntable.get(block.failure_type)',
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
def test_id_dispatch_allows_registry_lookup() -> None:
    tree = ast.parse("mapping = dict(registry)\nlookup = mapping.get\nlookup(block.failure_type)")
    _check_id_dispatch(tree, Path("solver.py"))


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


@pytest.mark.host
@pytest.mark.parametrize("source", [
    'import importlib\nimportlib.import_module("miniexp.solver")',
    'import importlib as lib\nTARGET = "miniexp.solver"\nlib.import_module(TARGET)',
    'from importlib import import_module as load\nload(name="miniexp.solver")',
    'import importlib\nload = importlib.import_module\nload("..solver", __package__)',
    'import importlib\nload = getattr(importlib, "import_module")\nload("miniexp.solver")',
    'import importlib\nmethod = "import_module"\nload = getattr(importlib, method)\nload("miniexp.solver")',
    'import importlib\ntarget = "math"\ntarget = "miniexp.solver"\nimportlib.import_module(target)',
    'import importlib\ntarget = "math"\ntarget = choose()\nimportlib.import_module(target)',
    '__import__("miniexp.solver")',
])
def test_dynamic_internal_import_mutations(source: str) -> None:
    with pytest.raises(AssertionError, match="dynamic import"):
        _imports_in_tree(ast.parse(source), "miniexp.contact", runtime_only=False)


@pytest.mark.host
def test_dynamic_external_import_still_visible_to_layer_checks() -> None:
    tree = ast.parse('import importlib\nmodule = importlib.import_module("warp")')
    assert "warp" in _imports_in_tree(tree, "miniexp.model", runtime_only=True)


# OpenCourant hm_cfg_files/config/CFG/radioss2026/INTER/inter_type7.cfg
# and starter/source/interfaces/int07/hm_read_inter_type07.F use both
# public card names and older reader aliases for the same switches.
_TYPE7_FLAGS = {
    "istf", "type7_istf", "ithe", "i_th", "igap", "iedge", "multimp", "ibag",
    "idel", "idel7", "icurv", "iadm", "itied", "ists", "irem_gap", "irem_i2",
    "ikrem", "icog", "ibc", "deactivate_x_bc", "deactivate_y_bc", "deactivate_z_bc",
    "inacti", "inactiv", "ivis2", "ifric", "ifiltr", "iform", "ithe_form", "iform1",
    "nradm", "isensor", "sens_id", "fric_id", "fct_idf", "fct_idk", "fct_id_k",
    "crx_fun", "type7_n1", "type7_n2", "iedge_type19",
}


def _check_contact_ir(tree: ast.Module) -> None:
    """Radioss flags must be resolved into semantic options at the reader boundary."""
    for node in ast.walk(tree):
        name = _referenced_name(node)
        if isinstance(node, (ast.arg, ast.keyword)):
            name = node.arg
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            name = node.value
        if name and name.lower() in _TYPE7_FLAGS:
            raise AssertionError(f"model/contact.py:{node.lineno} Radioss flag {name}")


@pytest.mark.host
def test_contact_ir_format_neutral() -> None:
    _check_contact_ir(_without_docstrings(REPO_ROOT / "miniexp/model/contact.py"))


@pytest.mark.host
@pytest.mark.parametrize("source", [
    "class PenaltyContact:\n    istf: int = 0",
    "self.Igap = 1",
    "def build(idel7): pass",
    'getattr(spec, "Inacti")',
    "PenaltyContact(inacti=1000)",
    *(f"class PenaltyContact:\n    {flag}: int = 0" for flag in (
        "Istf", "Igap", "Idel", "Idel7", "Inacti", "Iform", "Ifric", "Ifiltr",
        "Ithe", "Iadm", "Icurv", "Irem_gap", "Irem_i2", "Ibag", "Iedge", "Ivis2",
        "Multimp", "Itied", "Ists", "IBC", "Ithe_form", "Nradm", "Fric_ID",
    )),
])
def test_contact_ir_flag_mutations(source: str) -> None:
    with pytest.raises(AssertionError, match="Radioss flag"):
        _check_contact_ir(ast.parse(source))


def _shared_layer_paths() -> list[Path]:
    root = REPO_ROOT / "miniexp"
    return [
        *sorted((root / "elements").rglob("*.py")),
        *sorted((root / "contact").rglob("*.py")),
        root / "model/core.py", root / "model/entities.py", root / "model/contact.py",
        root / "solver.py", root / "_solver_kernels.py", root / "_contact_orchestrator.py",
        root / "resources.py",
    ]


@pytest.mark.host
def test_shared_layers_no_concrete_material_or_failure_coupling() -> None:
    """Keep law-specific dispatch in the IR and specs, including future registry entries."""
    from miniexp.model import FailureModel
    from miniexp.materials import MATERIAL_FACTORIES
    from miniexp.materials.failure import FAILURE_FACTORIES

    concrete_ids = set(MATERIAL_FACTORIES) | (set(FAILURE_FACTORIES) - {"none"})
    classes = _public_subclasses(Material) | _public_subclasses(FailureModel)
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
        for node in ast.walk(tree):
            name = _referenced_name(node)
            where = f"{path}:{getattr(node, 'lineno', 0)}"
            assert name not in law_modules | factories, f"{where} references {name}"
            if path not in shared:
                continue
            assert name not in forbidden, f"{where} references {name}"
            if isinstance(node, ast.Constant) and node.value in forbidden:
                pytest.fail(f"{where} hardcodes {node.value!r}")

    path = root / "model/materials.py"
    _check_class_dispatch(_without_docstrings(path), names, path)


@pytest.mark.host
def test_shared_layers_no_concrete_property_coupling() -> None:
    """New sections must not require changes to orchestration or resource planning."""
    from miniexp.model import entities, properties

    names = {cls.__name__ for cls in _public_subclasses(Property)}
    for path in _shared_layer_paths():
        tree = _without_docstrings(path)
        _check_class_dispatch(tree, names, path)
        for node in ast.walk(tree):
            name = _referenced_name(node)
            assert name not in names, f"{path}:{getattr(node, 'lineno', 0)} references {name}"
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value not in names, f"{path}:{node.lineno} references {node.value}"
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


def _warp_names(tree: ast.Module) -> dict[str, str]:
    """Resolve module and direct imports for both decorators and module options."""
    names = {}
    strings = _constant_strings(tree)
    bindings = [
        (name, ast.unparse(value)) for name, value in _assignments(tree)
        if isinstance(value, (ast.Name, ast.Attribute))
        or (isinstance(value, ast.Call) and _referenced_name(value.func) == "getattr")
    ]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "warp":
                    names[alias.asname or alias.name] = "warp"
        elif isinstance(node, ast.ImportFrom) and node.module == "warp":
            for alias in node.names:
                names[alias.asname or alias.name] = alias.name
        elif (isinstance(node, ast.Call) and _referenced_name(node.func) == "getattr"
              and len(node.args) >= 2):
            member = _string_value(node.args[1], strings)
            if member:
                bindings.append((ast.unparse(node), f"{ast.unparse(node.args[0])}.{member}"))
    while True:
        before = len(names)
        for module, kind in list(names.items()):
            if kind == "warp":
                for key in ("kernel", "func", "struct", "set_module_options"):
                    names[f"{module}.{key}"] = key
        for name, value in bindings:
            if value in names:
                names.setdefault(name, names[value])
        if len(names) == before:
            return names


@pytest.mark.host
@pytest.mark.parametrize("statement, decorator, expected", [
    ("import warp as w", "w.kernel()", "kernel"),
    ("import warp as wp\nw = wp", "w.kernel()", "kernel"),
    ("import warp as wp\nw = wp\nk = w.kernel", "k()", "kernel"),
    ("import warp as wp\nk = wp.kernel", "k()", "kernel"),
    ('import warp as wp\nk = getattr(wp, "kernel")', "k()", "kernel"),
    ('import warp as wp\nKEY = "func"\nf = getattr(wp, KEY)', "f", "func"),
    ('import warp as wp\nw = wp\ns = getattr(w, "struct")', "s", "struct"),
    ("from warp import func as f", "f", "func"),
    ("from warp import struct", "struct", "struct"),
])
def test_warp_decorator_aliases(statement: str, decorator: str, expected: str) -> None:
    tree = ast.parse(f"{statement}\n@{decorator}\nclass Probe: pass")
    dec, = tree.body[-1].decorator_list
    assert _warp_names(tree)[ast.unparse(dec.func if isinstance(dec, ast.Call) else dec)] == expected


def _check_warp_module(tree: ast.Module, rel: str) -> bool:
    """Validate Warp options and report whether this file defines Warp code."""
    warp = _warp_names(tree)
    partials = _aliases(tree, {"partial"}, direct=True)

    def decorator_name(dec: ast.expr) -> str | None:
        if isinstance(dec, ast.Call):
            if _referenced_name(dec.func) in partials and dec.args:
                return warp.get(ast.unparse(dec.args[0]))
            return warp.get(ast.unparse(dec)) or warp.get(ast.unparse(dec.func))
        return warp.get(ast.unparse(dec))

    # A configured decorator keeps the options from its factory call at the
    # assignment site. Check all possible bindings when an alias is reused.
    configured: dict[str, list[ast.Call]] = {}
    for target, value in _assignments(tree):
        if isinstance(value, ast.Call) and decorator_name(value) in {"kernel", "func", "struct"}:
            for alias in _aliases(tree, {target}, direct=True):
                configured.setdefault(alias, []).append(value)
    decorators = [
        (node, dec, decorator_name(dec))
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for use in node.decorator_list
        for dec in configured.get(ast.unparse(use), [use])
    ]
    if not any(name in ("kernel", "func", "struct") for _, _, name in decorators):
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
        and warp.get(ast.unparse(node.value.func)) == "set_module_options"
    ]
    assert calls, f"{rel} must call wp.set_module_options at module scope"
    for call in calls:
        assert call.args, f"{rel} needs explicit module options"
        _assert_forward_options(call.args[0], rel)
    strings = _constant_strings(tree)
    for node, dec, name in decorators:
        if name != "kernel":
            continue
        loc = f"{rel}:{dec.lineno}"
        assert isinstance(dec, ast.Call), f"{loc} needs kernel options"
        kw = {arg.arg: arg.value for arg in dec.keywords}
        backward = kw.get("enable_backward")
        assert isinstance(backward, ast.Constant) and backward.value is False, loc
        module = kw.get("module")
        module_name = _string_value(module, strings)
        if module is not None:
            assert module_name is not None, f"{loc} needs a constant module name"
        unique = module_name == "unique"
        if node not in tree.body:
            assert unique, f"{loc} must use a unique module for a kernel closure"
        if unique:
            assert "module_options" in kw, f"{loc} needs explicit unique module options"
            _assert_forward_options(kw["module_options"], loc)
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
@pytest.mark.parametrize("assignment, decorator", [
    ("k = wp.kernel(enable_backward=False)", "k"),
    ("from functools import partial\nk = partial(wp.kernel, enable_backward=False)", "k"),
    ("k = wp.kernel(enable_backward=False)\nconfigured = k", "configured"),
])
def test_warp_configured_decorator_in_host_module(assignment: str, decorator: str) -> None:
    source = f"import warp as wp\n{assignment}\n@{decorator}\ndef probe(): pass"
    rel = "miniexp/contact/penalty.py"
    with pytest.raises(AssertionError, match="set_module_options"):
        _check_warp_module(ast.parse(source), rel)
    options = 'wp.set_module_options({"fuse_fp": False, "enable_backward": False})'
    # Even fully configured kernels must be visible to the host-only file check.
    assert _check_warp_module(ast.parse(f"{source}\n{options}"), rel)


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

    # Host-only modules must stay free of @wp.* decorators so host edits never invalidate CUDA PTX cache.
    host_only = (
        "miniexp/elements/hex8.py",
        "miniexp/elements/tet4.py",
        "miniexp/elements/shell4.py",
        "miniexp/elements/tri3.py",
        "miniexp/elements/truss.py",
        "miniexp/elements/beam.py",
        "miniexp/elements/spring.py",
        "miniexp/elements/_common.py",
        "miniexp/contact/penalty.py",
        "miniexp/contact/surface.py",
        "miniexp/solver.py",
        "miniexp/_contact_orchestrator.py",
    )
    warp_rels = {p.relative_to(REPO_ROOT).as_posix() for p in warp_modules}
    for rel in host_only:
        assert rel not in warp_rels, f"Host-only module {rel} must not contain @wp.* decorators"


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
    "hex8", "tet4", "shell4", "qeph", "tri3", "truss", "beam", "spring4", "spring13",
])
def test_unique_element_modules(device: str, precision: str, family: str) -> None:
    """Load real specializations and verify that geometry and mass are shared."""
    import warp as wp

    from miniexp.elements._beam_kernels import _build_beam_kernels
    from miniexp.elements._hex8_kernels import _build_hex8_kernels
    from miniexp.elements._shell4_kernels import _build_shell4_kernels
    from miniexp.elements._shell4_qeph_kernels import _build_shell4_qeph_kernels
    from miniexp.elements._tet4_kernels import _build_tet4_kernels
    from miniexp.elements._tri3_kernels import _build_tri3_kernels
    from miniexp.elements._truss_kernels import _build_truss_kernels
    from miniexp.elements._spring_kernels import _build_spring4_kernels, _build_spring13_kernels
    from miniexp.precision import get_precision

    factory = {
        "hex8": _build_hex8_kernels,
        "tet4": _build_tet4_kernels,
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
        LAW_PLASTIC_STATE_COLS, LAW_STATE_COLS, _validate_failure_state_cols,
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
    }
    assert FAILURE_ALLOWED_LAWS == {"fail_composite": frozenset({"law25_composite"})}
    for law, cols in LAW_PLASTIC_STATE_COLS.items():
        valid = {"none"}
        if law == "law25_composite":
            valid.add("fail_composite")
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
            handler = get_element_handler(family)
            model = Model()
            model.add_nodes(np.zeros((handler.nodes_per_elem, 3)))
            model.add_material(mat)
            if spec.n_plastic_state:
                model.add_failure(JohnsonCookFailure(1, 1, D1=.5))
            plies = (ShellPly(0., .01),) if mat.requires_layered_shell else ()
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
