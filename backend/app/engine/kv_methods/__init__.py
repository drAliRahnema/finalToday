"""Importing this package registers every built-in eviction method.

To add a method later: create kv_bench/methods/my_method.py (see
kv_bench/methods/base.py for the interface + an example), then add one
import line below. To remove a method without deleting its file, either
comment out its import line here, or call
kv_bench.methods.base.unregister("method_name") at runtime.
"""
from . import base  # noqa: F401  (registry + interface)
from . import baselines  # noqa: F401  (full_kv, random, streaming_llm)
from . import h2o  # noqa: F401
from . import snapkv  # noqa: F401
from . import quest  # noqa: F401
from . import sparq  # noqa: F401
from . import duo_attention  # noqa: F401
from . import rocketkv  # noqa: F401
from . import fastgen  # noqa: F401
from . import kvzip  # noqa: F401
from . import lukv  # noqa: F401
from . import duet  # noqa: F401
from . import specattn  # noqa: F401
from . import pyramidkv  # noqa: F401
from . import adakv  # noqa: F401
from . import kivi  # noqa: F401
from . import kvquant  # noqa: F401
from . import palu  # noqa: F401
from . import rdkv  # noqa: F401
from . import kvpop  # noqa: F401
from . import foresightkv  # noqa: F401
from . import mmr_greedy  # noqa: F401

from .base import (  # noqa: F401
    EvictionMethod,
    LayerContext,
    SelectionResult,
    register,
    get_method,
    available_methods,
    unregister,
)
