from __future__ import annotations

import ast
import functools
import importlib
import inspect
import logging
from typing import TYPE_CHECKING, Dict, Generic, List, Optional, Set, Type, TypeVar

from rich.console import Console
from rich.table import Table

if TYPE_CHECKING:
    import torch
    from torch.utils.data import Dataset


def _extract_base_name(expr: ast.expr) -> Optional[str]:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    if isinstance(expr, ast.Subscript):
        return _extract_base_name(expr.value)
    return None


def discover_classes_ast(file_path: str, base_names: Set[str]) -> List[str]:
    """Statically discover top-level classes in ``file_path`` inheriting from ``base_names``.

    Resolves transitive inheritance within the same file without importing the module.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=file_path)

    class_bases: Dict[str, List[str]] = {}
    class_order: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = [b for b in (_extract_base_name(expr) for expr in node.bases) if b is not None]
            class_bases[node.name] = bases
            class_order.append(node.name)

    matched: Set[str] = set(base_names)
    changed = True
    while changed:
        changed = False
        for cls_name in class_order:
            if cls_name in matched:
                continue
            if any(b in matched for b in class_bases[cls_name]):
                matched.add(cls_name)
                changed = True

    return [
        cls_name
        for cls_name in class_order
        if cls_name in matched and cls_name not in base_names and not cls_name.startswith("_")
    ]


T = TypeVar("T")


class Registry(Generic[T]):
    """Lazy-capable class registry. Inherit from it to create factories."""

    _map: Dict[str, Dict[str, object]]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._map = dict()

    @classmethod
    def register(cls, class_type, key: Optional[str] = None):
        """Eagerly register a class object."""
        assert isinstance(class_type, type), "Registered object must be a class."
        cls._map[key or class_type.__name__] = {
            "cls": class_type,
            "module": class_type.__module__,
            "class_name": class_type.__name__,
            "path": inspect.getfile(class_type),
        }

    @classmethod
    def register_lazy(cls, key: str, module_path: str, class_name: str, file_path: str):
        """Register a class lazily without importing its module until ``get()`` is called."""
        cls._map[key] = {
            "cls": None,
            "module": module_path,
            "class_name": class_name,
            "path": file_path,
        }

    @classmethod
    def contains(cls, key: str) -> bool:
        return key in cls._map

    @classmethod
    def get_path(cls, key: str) -> Optional[str]:
        entry = cls._map.get(key)
        return entry["path"] if entry is not None else None

    @classmethod
    def get(cls, key: str, default=None, logger: logging.Logger = logging.root) -> T:
        """Retrieve a registered class, importing its module lazily on first access."""
        entry = cls._map.get(key)
        if entry is None:
            logger.debug("Get None from \"%s\" for key \"%s\".", cls.__name__, key)
            return default

        result = entry["cls"]
        if result is None:
            module = importlib.import_module(entry["module"])
            result = getattr(module, entry["class_name"])
            entry["cls"] = result

        if isinstance(result, functools.partial):
            logger.debug("Get <%s.%s> from \"%s\".", result.func.__module__, result.func.__qualname__, cls.__name__)
        else:
            logger.debug("Get <%s.%s> from \"%s\".", result.__module__, result.__qualname__, cls.__name__)
        return result

    @classmethod
    def summary(cls) -> None:
        """Print a Rich table summarizing all registered entries."""
        table = Table(title=cls.__name__)
        table.add_column("Name", justify="left", style="cyan", no_wrap=True)
        table.add_column("Path", justify="left", style="green")

        for k, v in sorted(cls._map.items()):
            table.add_row(k, str(v["path"]))

        console = Console()
        console.print(table)


class ModelRegistry(Registry[Type["torch.nn.Module"]]):
    pass


class DataRegistry(Registry[Type["Dataset"]]):
    pass
