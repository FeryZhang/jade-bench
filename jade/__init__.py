"""JADE-Bench: joint accuracy-deadline evaluation of compressed models for embedded perception.

The metric API is dependency-light (NumPy + pandas) and works on any per-event log::

    >>> import jade
    >>> d = jade.decompose(correct=[1, 0, 1, 1], latency=[40, 120, 130, 60], deadline=100)
    >>> d.TCR, d.CL, d.WL
    (0.5, 0.25, 0.25)

Measurement (``jade.harness``), dataset adapters (``jade.datasets``), the application-layer
replay (``jade.replay``) and plotting (``jade.figures``) are imported on demand.
"""
from .logstore import load_events
from .metrics import (OUTCOMES, Decomposition, average_precision, bootstrap, deadline_sweep,
                      decompose, format_decomposition, outcomes)

__version__ = "1.0.0"
PROTOCOL_VERSION = "1.0"

__all__ = ["OUTCOMES", "Decomposition", "average_precision", "bootstrap", "deadline_sweep",
           "decompose", "format_decomposition", "load_events", "outcomes", "__version__", "PROTOCOL_VERSION"]
