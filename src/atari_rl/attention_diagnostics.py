"""Bounded, explicitly typed attention-weight capture and headless rendering."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from os.path import relpath
from pathlib import Path

import torch

from .artifacts import atomic_json, digest
from .operators import MAX_EVENTS, OperatorRecorder, write_operators


MAX_BYTES = 64 * 1024 ** 2
MAX_SAMPLES = 8
SCALES = ('small', 'medium', 'large')
_capture = ContextVar('atari_attention_capture', default=None)
_suspended = ContextVar('atari_attention_suspended', default=False)


def batch_tokens(x):
    return (1, x.shape[0]) if x.ndim == 2 else tuple(x.shape[:2])


def weight_bytes(x, heads):
    batch, tokens = batch_tokens(x)
    return batch * heads * tokens ** 2 * max(4, x.element_size())


def heads_for(selection, count):
    if selection == 'averaged':
        return ()
    if selection == 'all':
        return tuple(range(count))
    if (not isinstance(selection, tuple) or not selection or len(set(selection)) != len(selection)
            or any(type(i) is not int or not 0 <= i < count for i in selection)):
        raise ValueError(f'attention heads must be unique zero-based indices below {count}')
    return selection


def check_layout(weights, shape):
    if weights is None or tuple(weights.shape) != shape:
        raise RuntimeError(f'attention weights did not match the requested shape {shape}')


@dataclass(frozen=True)
class AttentionMap:
    scale: str
    forward_index: int
    sample: tuple[int, int]
    grid: tuple[int, int] | None
    heads: tuple[int, ...]
    returned_shape: tuple[int, ...]
    weights: torch.Tensor

    @property
    def averaged_heads(self):
        return not self.heads


class AttentionCapture:
    def __init__(self, branches, heads, sample, max_samples, every, max_weight_bytes, max_retained_bytes):
        if not branches or len(set(branches.values())) != len(branches):
            raise ValueError('attention capture requires distinct, named branches')
        for value, maximum in ((max_samples, MAX_SAMPLES), (max_weight_bytes, MAX_BYTES),
                               (max_retained_bytes, MAX_BYTES)):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f'attention limits must be positive integers up to {maximum}')
        if (type(every) is not int or every < 1 or len(sample) != 2
                or any(type(i) is not int or i < 0 for i in sample)):
            raise ValueError('invalid capture interval or batch/time sample')
        self.branches = {block: (scale, heads_for(heads, block.mha.num_heads))
                         for scale, block in branches.items()}
        self.sample, self.every, self.max_samples = tuple(sample), every, max_samples
        self.max_weight_bytes, self.max_retained_bytes = max_weight_bytes, max_retained_bytes
        self.calls = dict.fromkeys(branches, 0)
        self.retained = dict.fromkeys(branches, 0)
        self.maps = []
        self.skipped = {}
        self.retained_bytes = 0

    def select(self, block, x, grid, batch_time):
        scale, heads = self.branches[block]
        call = self.calls[scale]
        self.calls[scale] += 1
        if call % self.every or self.retained[scale] >= self.max_samples:
            return None
        batch, tokens = batch_tokens(x)
        b, t = self.sample
        batches, times = batch_time or (batch, 1)
        if batches * times != batch or b >= batches or t >= times:
            raise ValueError('attention batch/time sample is outside the input')
        if grid is not None and grid[0] * grid[1] != tokens:
            raise ValueError('attention grid does not match the token axis')
        if weight_bytes(x, block.mha.num_heads) > self.max_weight_bytes:
            self.skipped[scale] = 'weight_budget_exceeded'
            return None
        size = max(1, len(heads)) * tokens ** 2 * max(4, x.element_size())
        if self.retained_bytes + size > self.max_retained_bytes:
            self.skipped[scale] = 'retention_budget_exceeded'
            return None
        shape = (batch, block.mha.num_heads, tokens, tokens) if heads else (batch, tokens, tokens)
        return scale, call, heads, b * times + t, shape if x.ndim == 3 else shape[1:]

    def retain(self, selection, weights, grid, *, fully_masked=None):
        scale, call, heads, index, shape = selection
        check_layout(weights, shape)
        unbatched = len(shape) == (3 if heads else 2)
        selected = weights.detach() if unbatched else weights.detach()[index]
        if heads:
            selected = selected[list(heads)]
        selected = selected.to(device='cpu', copy=True)
        if fully_masked is not None:
            empty = fully_masked if unbatched else fully_masked[index]
            selected.masked_fill_(empty.to(device='cpu'), 0)
        self.maps.append(AttentionMap(scale, call, self.sample, grid, heads, shape, selected))
        self.retained[scale] += 1
        self.retained_bytes += selected.numel() * selected.element_size()


@contextmanager
def capture_attention(branches, *, heads='averaged', sample=(0, 0), max_samples=1, every=1,
                      max_weight_bytes=MAX_BYTES, max_retained_bytes=MAX_BYTES):
    """Capture up to max_samples forwards per branch and release the scope on exit."""
    state = AttentionCapture(branches, heads, sample, max_samples, every, max_weight_bytes, max_retained_bytes)
    token = _capture.set(state)
    try:
        yield state
    except BaseException:
        state.maps.clear()
        state.retained_bytes = 0
        raise
    finally:
        _capture.reset(token)


@contextmanager
def suspend_attention_capture():
    token = _suspended.set(True)
    try:
        yield
    finally:
        _suspended.reset(token)


def capture_state(block):
    if _suspended.get():
        return None, False
    state = _capture.get()
    if state is not None and block in state.branches:
        return state, False
    return None, block.record_attention


def render_attention(weights, heads, path=None, *, title=None):
    """Render query-by-key matrices without importing or switching pyplot backends."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    panels = weights if heads else weights.unsqueeze(0)
    columns = min(4, len(panels))
    rows = (len(panels) + columns - 1) // columns
    figure = Figure(figsize=(3 * columns, 3 * rows), layout='constrained')
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots(rows, columns, squeeze=False).ravel()
    for i, (axis, matrix) in enumerate(zip(axes, panels)):
        axis.imshow(matrix.float().numpy(), cmap='viridis', aspect='auto', interpolation='nearest')
        axis.set(title=f'Head {heads[i]}' if heads else 'Averaged heads', xlabel='Key token', ylabel='Query token')
    for axis in axes[len(panels):]:
        axis.set_visible(False)
    if title:
        figure.suptitle(title)
    if path is not None:
        figure.savefig(path)
    else:
        canvas.draw()


class EvaluationAttention:
    """Keep only requested raw observations and render after the rollout ends."""

    def __init__(self, directory, samples, scale, heads, *, dispatch=False):
        self.directory = Path(directory).resolve()
        if not 1 <= len(samples) <= MAX_SAMPLES or len(set(samples)) != len(samples):
            raise ValueError(f'choose one to {MAX_SAMPLES} distinct attention samples')
        if any(len(s) != 2 or any(type(i) is not int or i < 0 for i in s) for s in samples):
            raise ValueError('attention samples must be nonnegative EPISODE:STEP pairs')
        if scale not in (*SCALES, 'all'):
            raise ValueError(f'invalid attention scale: {scale}')
        if dispatch and len(samples) != 1:
            raise ValueError('attention dispatch requires exactly one selected observation')
        self.samples = tuple(sorted(samples))
        self.scales = SCALES if scale == 'all' else (scale,)
        self.heads = heads
        self.dispatch = dispatch
        self.observations = {}

    def validate_paths(self, run_dir, output):
        if self.directory.is_relative_to(run_dir.resolve()):
            raise ValueError('attention output must be outside the source run')
        output = output.resolve()
        if output.is_relative_to(self.directory) or self.directory.is_relative_to(output):
            raise ValueError('evaluation receipt and attention output must not contain each other')
        if self.directory.exists():
            raise FileExistsError(self.directory)

    def observe(self, episode, step, obs):
        key = (episode, step)
        if key in self.samples:
            self.observations[key] = obs.copy()

    def branches(self, model):
        multiscale = model.q_net.features_extractor.cnn.attention_block
        branches = {scale: getattr(multiscale, f'attn_{scale}') for scale in self.scales}
        for block in branches.values():
            heads_for(self.heads, block.mha.num_heads)
        return branches

    def _render_sample(self, model, branches, episode, step, obs, identity):
        observation_sha256 = sha256(obs.tobytes()).hexdigest()
        with torch.inference_mode():
            pixels = model.policy.obs_to_tensor(obs)[0]
            if self.dispatch:
                normal = OperatorRecorder(pixels.device, compile_enabled=False, max_events=MAX_EVENTS // 2)
                captured = OperatorRecorder(pixels.device, compile_enabled=False, max_events=MAX_EVENTS // 2)
                with normal, suspend_attention_capture():
                    baseline = model.q_net(pixels)
                with captured, capture_attention(branches, heads=self.heads) as capture:
                    output = model.q_net(pixels)
            else:
                with capture_attention(branches, heads=self.heads) as capture:
                    model.q_net(pixels)
        maps = []
        for item in capture.maps:
            name = f'episode-{episode}-step-{step}-{item.scale}.png'
            path = self.directory / name
            render_attention(item.weights, item.heads, path, title=f'{item.scale} · episode {episode} · step {step}')
            maps.append(dict(path=name, sha256=digest(path), scale=item.scale, heads=item.heads,
                             forward_index=item.forward_index,
                             averaged_heads=item.averaged_heads, returned_shape=item.returned_shape,
                             retained_shape=list(item.weights.shape), weight_dtype=str(item.weights.dtype),
                             grid=item.grid, token_order='row_major', batch_index=0, time_index=0))
        result = dict(status='captured' if len(maps) == len(branches) else 'partial' if maps else 'skipped',
                      observation_sha256=observation_sha256, maps=maps, skipped=capture.skipped)
        if self.dispatch:
            no_weights, with_capture = normal.report(), captured.report()
            finite = bool(baseline.isfinite().all() and output.isfinite().all())
            difference = (baseline.double() - output.double()).abs().max().item() if finite else None
            receipt = dict(
                schema_version=1, **identity, episode=episode, step=step, observation_sha256=observation_sha256,
                requested_scales=self.scales, requested_heads=self.heads, skipped=capture.skipped,
                retained_bytes={item.scale: item.weights.numel() * item.weights.element_size() for item in capture.maps},
                output_agreement=dict(finite=finite, equal=torch.equal(baseline, output), max_abs_difference=difference,
                                      greedy_action_equal=torch.equal(baseline.argmax(-1), output.argmax(-1))
                                      if finite else None),
                no_weights=no_weights, with_capture=with_capture,
            )
            result['dispatch'] = write_operators(self.directory / 'attention-dispatch.json', receipt,
                                                 [no_weights, with_capture])
        return result

    def write(self, model, branches, output, identity):
        self.directory.mkdir(parents=True, exist_ok=False)
        flags = [(module, module.training) for module in model.q_net.modules()]
        rows = []
        try:
            model.q_net.eval()
            for episode, step in self.samples:
                obs = self.observations.pop((episode, step), None)
                result = ({'status': 'not_reached'} if obs is None else
                          self._render_sample(model, branches, episode, step, obs, identity))
                rows.append(dict(episode=episode, step=step, **result))
        finally:
            self.observations.clear()
            for module, training in flags:
                module.training = training
        index = self.directory / 'attention.json'
        atomic_json(index, dict(schema_version=1, **identity, samples=rows, requested_scales=self.scales,
                                requested_heads=self.heads, max_weight_bytes=MAX_BYTES,
                                max_retained_bytes=MAX_BYTES, index_origin=0, dispatch_requested=self.dispatch),
                    replace=False)
        return dict(path=relpath(index, output.resolve().parent), sha256=digest(index))
