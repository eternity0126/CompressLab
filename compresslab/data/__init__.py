import os

from compresslab.utils.registry import DataRegistry, discover_classes_ast

SKIP_FILES = {"__init__.py", "base.py", "rawvideo.py"}
DATASET_BASE_NAMES = {"Dataset", "BaseDataset"}

_current_dir = os.path.dirname(os.path.abspath(__file__))

for _file in sorted(os.listdir(_current_dir)):
    _file_path = os.path.join(_current_dir, _file)
    if not (os.path.isfile(_file_path) and _file.endswith(".py") and _file not in SKIP_FILES):
        continue
    _module_path = _file_path.replace(os.sep, ".").removesuffix(".py")
    _idx = _module_path.rfind("compresslab")
    if _idx != -1:
        _module_path = _module_path[_idx:]

    for _cls_name in discover_classes_ast(_file_path, DATASET_BASE_NAMES):
        DataRegistry.register_lazy(
            key=_cls_name,
            module_path=_module_path,
            class_name=_cls_name,
            file_path=_file_path,
        )


def __getattr__(name: str):
    if name == "DataModule":
        from .base import DataModule

        return DataModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
