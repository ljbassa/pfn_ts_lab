"""Expose ordinary scalar or vector torch modules through one multi-output API."""
from torch import nn
from .base import ScalarBackbone, MultiOutputBackbone


class _ModuleAdapter:
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module=module
        self.debug_only=bool(getattr(module,'debug_only',False))

    def adaptation_modules(self, mode, last_n):
        # Custom modules can optionally expose their own head/block selection.
        selector=getattr(self.module,'adaptation_modules',None)
        if callable(selector): return selector(mode,last_n)
        return super().adaptation_modules(mode,last_n)

    def identity(self):
        return {**super().identity(),
                'module':f'{type(self.module).__module__}:{type(self.module).__qualname__}'}


class MultiOutputModuleAdapter(_ModuleAdapter, MultiOutputBackbone):
    def forward(self, x_context, y_context, x_query):
        return self.module(x_context,y_context,x_query)


class ScalarModuleAdapter(_ModuleAdapter, ScalarBackbone):
    def forward_scalar(self, x_context, y_context, x_query):
        return self.module(x_context,y_context,x_query)
