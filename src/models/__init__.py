"""Model package with lazy imports.

Importing this package must not require torch/faiss/opencv: light modules
such as ``models.thresholding`` (numpy/scipy only) stay importable in a
minimal environment, e.g. CI jobs that only run the statistical tests.
Heavy classes are loaded on first attribute access (PEP 562).
"""

import importlib

_LAZY = {
    "EnhancedAnomalyInspector": ".anomaly_inspector",
    "SymmetryAwareFeatureExtractor": ".symmetry_feature_extractor",
    "MemoryBank": ".memory_bank",
}

__all__ = sorted(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        module = importlib.import_module(_LAZY[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
