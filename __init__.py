"""
Top-level package for logomaskernode (ComfyUI custom node).
"""

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]

__author__ = "Chigozie Ifenji"
__email__ = "chigozie@bloomstudios.ai"
__version__ = "0.0.1"

# Import the node definitions
from .src.logomaskernode.nodes import NODE_CLASS_MAPPINGS
from .src.logomaskernode.nodes import NODE_DISPLAY_NAME_MAPPINGS
