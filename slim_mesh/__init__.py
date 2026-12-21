"""Slim Mesh — quota-aware task queue & OpenCode auto-resume orchestrator."""

from slim_mesh.config import MeshConfig, load_config
from slim_mesh.db import MeshDB

__version__ = "1.0.0"

__all__ = ["MeshConfig", "MeshDB", "__version__", "load_config"]
