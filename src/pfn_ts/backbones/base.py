"""One multi-output interface, including PFNs with an internal scalar core."""
from abc import ABC, abstractmethod
import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


def _run_prediction(function, xc, yc, xq, *, recompute):
    if recompute and torch.is_grad_enabled():
        return checkpoint(function, xc, yc, xq, use_reentrant=False, preserve_rng_state=True)
    return function(xc, yc, xq)


class PredictionBackbone(nn.Module, ABC):
    debug_only = False
    task_chunk_size = 1
    checkpoint_tasks = False
    checkpoint_per_task = False

    def predict(self, x_context: Tensor, y_context: Tensor, x_query: Tensor) -> Tensor:
        """Run the common forward contract with configured activation recomputation.

        PFNs checkpoint their internal chunks; a native multi-output module is
        checkpointed as one call. Neither path changes inputs or output shape.
        """
        return _run_prediction(self, x_context, y_context, x_query,
                               recompute=self.checkpoint_tasks and not self.checkpoint_per_task)

    def adaptation_modules(self, mode: str, last_n: int) -> list[nn.Module]:
        if mode == 'full': return [self]
        if mode == 'frozen': return []
        raise NotImplementedError(f'{type(self).__name__} does not support policy {mode}')

    def configure_policy(self, mode: str, last_n: int = 1) -> None:
        if mode not in {'frozen', 'head', 'last_blocks', 'full', 'attention', 'sample_attention', 'lora'}:
            raise ValueError(f'Unknown adaptation policy: {mode}')
        selected = self.adaptation_modules(mode,last_n)
        for p in self.parameters(): p.requires_grad_(False)
        for module in selected:
            for p in module.parameters(): p.requires_grad_(True)
        self.adaptation_mode=mode
        self._adaptation_modules=selected
        if mode != 'frozen' and not any(p.requires_grad for p in self.parameters()):
            raise ValueError('Policy selected no trainable backbone parameters')
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        policy=getattr(self,'adaptation_mode',None)
        if policy=='frozen':
            super().train(False)
        elif mode and policy in {'head','last_blocks','attention','sample_attention','lora'}:
            if any(module is self for module in self._adaptation_modules):
                return self
            # Keep frozen dropout/BatchNorm deterministic, without disabling autograd.
            super().train(False)
            for module in self._adaptation_modules: module.train(True)
        return self

    def identity(self) -> dict:
        return {'adapter':type(self).__name__, 'debug_only':self.debug_only}


class MultiOutputBackbone(PredictionBackbone):
    @abstractmethod
    def forward(self, x_context: Tensor, y_context: Tensor, x_query: Tensor) -> Tensor:
        """[B,L,P], [B,L,C], [B,H,P] -> [B,H,C]; preserve d output / d X."""
        raise NotImplementedError


class ScalarBackbone(MultiOutputBackbone):
    """Multi-output module that reuses one scalar PFN for every target variable.

    Registered parameters stay on the original subclass (for example
    LimiXBackbone.core), preserving existing checkpoints and optimizer ordering.
    Only forward_scalar sees flattened [B*C,L] labels; callers always pass all
    observed channels as [B,L,C]. Every task retains all P input features.
    """
    checkpoint_per_task = True

    @abstractmethod
    def forward_scalar(self, x_context: Tensor, y_context: Tensor, x_query: Tensor) -> Tensor:
        """Internal scalar core: [K,L,P], [K,L], [K,H,P] -> [K,H]."""
        raise NotImplementedError

    def check_task_batch(self, task_batch: int, lookback: int) -> None:
        """Optional native-core limit, independent of the number of channels."""

    def iter_task_predictions(self, x_context, y_context, x_query, *,
                              task_chunk_size=None, checkpoint_tasks=None,
                              task_start=0, task_stop=None):
        """Yield (start, stop, [K,H]) for memory-bounded loss/backward.

        This training hook takes the same full inputs as forward. A caller can
        backpropagate one chunk and release its graph before requesting the next;
        task expansion and every native PFN call stay inside this module.
        Task order is (batch 0, channel 0..C-1), (batch 1, channel 0..C-1), ...
        Optional task bounds partition existing chunks for target parallelism;
        they never change the original chunk boundaries or input features.
        """
        check_multi_output_contract(x_context, y_context, x_query)
        b, l, c = y_context.shape
        h = x_query.shape[1]
        size = self.task_chunk_size if task_chunk_size is None else task_chunk_size
        if isinstance(size, bool) or int(size) != size or size < 1:
            raise ValueError('task_chunk_size must be a positive integer')
        size = int(size)
        end = b*c if task_stop is None else task_stop
        if (type(task_start) is not int or type(end) is not int or
                not 0 <= task_start < end <= b*c or task_start % size or
                (end != b*c and end % size)):
            raise ValueError('Task bounds must select complete canonical target chunks')
        self.check_task_batch(min(b*c, size), l)
        recompute = self.checkpoint_tasks if checkpoint_tasks is None else checkpoint_tasks
        labels = y_context.transpose(1, 2).reshape(b*c, l)
        for start in range(task_start, end, size):
            stop = min(start+size, end)
            ids = torch.arange(start, stop, device=y_context.device)
            episodes = torch.div(ids, c, rounding_mode='floor')
            xc = x_context.index_select(0, episodes)
            xq = x_query.index_select(0, episodes)
            yc = labels[start:stop]
            prediction = _run_prediction(self.forward_scalar, xc, yc, xq, recompute=recompute)
            if not isinstance(prediction, Tensor) or tuple(prediction.shape) != (stop-start, h):
                raise ValueError(f'Expected scalar core output {(stop-start, h)}')
            if not torch.isfinite(prediction).all():
                raise FloatingPointError('Scalar core returned NaN/Inf predictions')
            yield start, stop, prediction
            del prediction, xc, yc, xq, ids, episodes

    def forward(self, x_context, y_context, x_query):
        outputs = [prediction for _, _, prediction in
                   self.iter_task_predictions(x_context, y_context, x_query)]
        b, _, c = y_context.shape
        h = x_query.shape[1]
        return torch.cat(outputs, dim=0).reshape(b, c, h).transpose(1, 2)


def check_contract(xc,yc,xq):
    if xc.ndim!=3 or xq.ndim!=3 or yc.shape!=xc.shape[:2]:
        raise ValueError('Expected xc[B,L,P], yc[B,L], xq[B,H,P]')
    if xc.shape[0]!=xq.shape[0] or xc.shape[-1]!=xq.shape[-1]:
        raise ValueError('Context/query batch and feature dimensions must agree')
    if xc.shape[1]<2 or xq.shape[1]<1:
        raise ValueError('Need at least two context rows and one query row')
    if not all(torch.isfinite(x).all() for x in [xc,yc,xq]):
        raise ValueError('Backbone inputs contain NaN/Inf')


def check_multi_output_contract(xc,yc,xq):
    if yc.ndim!=3 or yc.shape[0]<1 or yc.shape[-1]<1:
        raise ValueError('Expected xc[B,L,P], yc[B,L,C], xq[B,H,P], with B,C >= 1')
    check_contract(xc,yc[...,0],xq)
    if not torch.isfinite(yc).all():
        raise ValueError('Backbone inputs contain NaN/Inf')
