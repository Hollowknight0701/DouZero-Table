"""Portable inference build: load training-only dependencies on demand."""

def train(*args, **kwargs):
    from .dmc import train as implementation
    return implementation(*args, **kwargs)
from .arguments import parser
