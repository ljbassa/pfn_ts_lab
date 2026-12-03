"""Chronos-2-style local reference generator. No optional model dependencies."""
from .config import validate_config, VERSION, FAST_VERSION

def sample_system(*args, **kwargs):
    from .core import sample_system as implementation
    return implementation(*args, **kwargs)

def generate_raw(*args, **kwargs):
    from .core import generate_raw as implementation
    return implementation(*args, **kwargs)

def make_episode(*args, **kwargs):
    from .core import make_episode as implementation
    return implementation(*args, **kwargs)

__all__ = ['validate_config','sample_system','generate_raw','make_episode','VERSION','FAST_VERSION']
