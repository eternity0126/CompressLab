import os

from compresslab.utils.constant import MODEL_DEFAULT_FILENAME
from compresslab.utils.registry import ModelRegistry, discover_classes_ast

SKIP_DIRS = {"__pycache__", "base", "tmp"}
MODEL_BASE_NAMES = {
    "Module",
    "CompressionModel",
    "SimpleVAECompressionModel",
    "BasicTrainer",
    "LatentDiffusion",
    "LightningModule",
    "TraditionalCodec",
    "PillowCodec",
    "BinaryCodec",
}

_current_dir = os.path.dirname(os.path.abspath(__file__))

for _task_dir in sorted(os.listdir(_current_dir)):
    _task_path = os.path.join(_current_dir, _task_dir)
    if _task_dir in SKIP_DIRS or not os.path.isdir(_task_path):
        continue
    for _root, _, _files in os.walk(_task_path):
        for _file in _files:
            if _file != MODEL_DEFAULT_FILENAME:
                continue
            _models_file = os.path.join(_root, _file)
            _module_path = _models_file.replace(os.sep, ".").removesuffix(".py")
            _idx = _module_path.rfind("compresslab")
            if _idx != -1:
                _module_path = _module_path[_idx:]

            for _cls_name in discover_classes_ast(_models_file, MODEL_BASE_NAMES):
                ModelRegistry.register_lazy(
                    key=_cls_name,
                    module_path=_module_path,
                    class_name=_cls_name,
                    file_path=_models_file,
                )
