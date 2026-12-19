"""Rubble physics for Blender: bake a scene's rigid body world with Rubble's GPU engine.

Blender stays the source of truth (the Rigid Body World, each object's rigid body settings,
rigid body constraints); Rubble replaces only the solver. `bake()` / `clear()` from Python.
"""

from .bake import bake, clear  # noqa: F401
from . import export  # noqa: F401  (the module: export.export, export.write)
