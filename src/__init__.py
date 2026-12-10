"""GroceryMerged dataset cleaning and SE-ResNeXt50 training package."""

import os
from pathlib import Path

_DEFAULT_CACHE = Path(__file__).resolve().parent.parent / ".cache"
_MIOPEN_CACHE = _DEFAULT_CACHE / "miopen"
_MIOPEN_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_USER_DB_PATH", str(_MIOPEN_CACHE))
os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", str(_MIOPEN_CACHE))
if (_DEFAULT_CACHE / "huggingface").exists():
    os.environ.setdefault("HF_HOME", str(_DEFAULT_CACHE / "huggingface"))
