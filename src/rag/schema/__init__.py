"""
Schema 管理套件

提供知識圖譜 Schema 生成與管理功能
"""

from .evolution import evolve_schema_with_pydantic, run_iterative_schema_induction

__all__ = [
    "get_schema_by_method",
    "evolve_schema_with_pydantic",
    "run_iterative_schema_induction",
]


def get_schema_by_method(*args, **kwargs):
    """延遲載入 factory，避免 import 時強制拉起 atlas_rag / faiss。"""
    from .factory import get_schema_by_method as _impl
    return _impl(*args, **kwargs)
