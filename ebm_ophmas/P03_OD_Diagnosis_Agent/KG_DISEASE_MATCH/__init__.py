# KG_DISEASE_MATCH/__init__.py
# 导入子模块中的核心类 / import the core class from the sub-module
from .kg_disease_match import HPODiseaseMatcher

# 对外公开的核心类 / public API of this package
__all__ = ["HPODiseaseMatcher"]
