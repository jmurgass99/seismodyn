"""Service layer de DynamicsJm — funciones puras tipadas.

Estos servicios envuelven `BuildingGenerator`, MRSA, IDA, control y pbee
con dataclasses inmutables de entrada/salida. Reutilizables desde GUI Tk,
dashboard Streamlit, REST API y el job queue.
"""
from . import analysis, control, pbee
__all__ = ["analysis", "control", "pbee"]
