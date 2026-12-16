from .alternatives import ILS, RKGA, RKPSO
from .classic import ABC, GA, GWO, PSO
from .heuristics import MCT, MaxMin, MinMin, RoundRobin
from .proposed import DRGWO
from .reference import GWORef
from .refine import RKGAAnchor, RKGARefine

REGISTRY = {
    "RR": RoundRobin,
    "MCT": MCT,
    "MinMin": MinMin,
    "MaxMin": MaxMin,
    "GA": GA,
    "PSO": PSO,
    "ABC": ABC,
    "GWO": GWO,
    "GWO-REF": GWORef,
    "DR-GWO": DRGWO,
    "RKGA": RKGA,
    "RKPSO": RKPSO,
    "ILS": ILS,
    # names used in the test phase and the manuscript
    "DR-BRKGA": RKGA,
    "DR-PSO": RKPSO,
    # second study phase: DR-BRKGA with constrained reliability-and-cost refinement
    "DR-BRKGA-RC": RKGARefine,
    "DR-BRKGA-H": RKGAAnchor,
}


def make(kind: str, params: dict | None = None):
    """Instantiate an algorithm by registry name with keyword parameters."""
    return REGISTRY[kind](**(params or {}))


__all__ = ["REGISTRY", "make", "RoundRobin", "MCT", "MinMin", "MaxMin", "GA", "PSO", "ABC",
           "GWO", "GWORef", "DRGWO", "RKGA", "RKPSO", "ILS", "RKGARefine", "RKGAAnchor"]
