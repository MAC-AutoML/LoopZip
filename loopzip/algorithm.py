"""Cross-invocation scoring and weight-tied value correction for LoopVL."""

import functools
import importlib

import torch

from .aggregation import aggregate
from .config import schedule

CG_ITERATIONS = 32
CG_RELATIVE_TOLERANCE = 1e-5
STATS_KEY = "loopzip"


def without_autocast(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with (
            torch.autocast("cuda", enabled=False),
            torch.autocast("cpu", enabled=False),
        ):
            return fn(*args, **kwargs)

    return wrapped


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def query_rows(st, max_queries):
    prefix = st.token_type[0] == 1
    rows = (st.ins & prefix & ~st.vis).nonzero(as_tuple=True)[0]
    if not rows.numel():
        rows = (prefix & ~st.vis).nonzero(as_tuple=True)[0]
    require(rows.numel() > 0, "At least one prefix text query is required")
    index = (
        torch.linspace(
            0, len(rows) - 1, min(max_queries, len(rows)), device=rows.device
        )
        .round()
        .long()
    )
    return rows[index]


def sampled_mask(mask, queries, full_rows):
    if mask is None:
        return None
    require(
        isinstance(mask, torch.Tensor)
        and mask.ndim == 4
        and mask.shape[-2] in (1, full_rows),
        "Unsupported native mask",
    )
    return mask if mask.shape[-2] == 1 else mask.index_select(-2, queries)


def native_visibility(attn, q, k, mask, options):
    """Materialize original-coordinate visibility before rectangular KV pruning.

    Native SDPA defaults to causal only when its mask is absent and Q>1.
    Explicit masks keep PrefixLM visibility; an explicit causal flag is also
    respected. Never let a shorter rectangular K imply a new causal diagonal.
    """
    flag = options.get("is_causal")
    causal = (
        (mask is None and q.shape[-2] > 1 and getattr(attn, "is_causal", True))
        if flag is None
        else bool(flag)
    )
    if mask is None:
        mask = torch.ones(
            1, 1, q.shape[-2], k.shape[-2], device=q.device, dtype=torch.bool
        )
    if causal:
        require(
            q.shape[-2] == k.shape[-2],
            "Observed original prompt must have aligned native Q/K positions",
        )
        allowed = (
            torch.arange(k.shape[-2], device=q.device)[None]
            <= torch.arange(q.shape[-2], device=q.device)[:, None]
        )
        mask = (
            (mask & allowed)
            if mask.dtype == torch.bool
            else mask.masked_fill(~allowed, -torch.inf)
        )
    return mask


@torch.no_grad()
@without_autocast
def readout(q, k, v, mask, scaling):
    """Native rotated Q/K and native V; actual protected-key normalization."""
    require(
        q.ndim == k.ndim == v.ndim == 4
        and q.shape[0] == k.shape[0] == 1
        and k.shape == v.shape
        and q.shape[1] == k.shape[1],
        "Native MHA geometry required",
    )
    require(all(torch.isfinite(x).all() for x in (q, k, v)), "Nonfinite native QKV")
    logits = q[0].float() @ k[0].float().transpose(-1, -2) * float(scaling)
    if mask is not None:
        logits = (
            logits.masked_fill(~mask[0], -torch.inf)
            if mask.dtype == torch.bool
            else logits + mask[0].float()
        )
    a = logits.softmax(-1)
    output = a @ v[0].float()
    require(
        torch.isfinite(a).all() and torch.isfinite(output).all(),
        "Nonfinite native readout",
    )
    return dict(logits=logits, attention=a, output=output, values=v[0].float())


@torch.no_grad()
@without_autocast
def deleted_targets(views, kept_rows, visual_columns):
    attentions, targets = [], []
    for view in views:
        a = view["logits"][:, :, kept_rows].softmax(-1)
        attentions.append(a[:, :, visual_columns])
        targets.append(view["output"] - a @ view["values"][:, kept_rows])
    return attentions, targets


@torch.no_grad()
@without_autocast
def correction_scale(current_a, correction, current_error, gates, output_weight):
    """One scalar across ALL heads after the actual gate and W_O map."""

    def psi(value):
        x = value.transpose(0, 1) * gates.float()
        return x.reshape(x.shape[0], -1) @ output_weight.float().T

    effect, target = (
        psi(current_a.float() @ correction.float()),
        psi(current_error.float()),
    )
    denominator = effect.square().sum()
    require(
        torch.isfinite(effect).all()
        and torch.isfinite(target).all()
        and torch.isfinite(denominator),
        "Nonfinite correction scale inputs",
    )
    gamma = (
        ((effect * target).sum() / denominator).clamp(0, 1)
        if denominator > 0
        else denominator.new_zeros(())
    )
    require(torch.isfinite(gamma), "Nonfinite correction scale")
    return gamma


@torch.no_grad()
@without_autocast
def post_o_map(value, gates, weight):
    """Native-head responses [H,P,Dh] -> frozen post-O response [P,D]."""
    x = value.float().transpose(0, 1) * gates.float()
    return x.reshape(x.shape[0], -1) @ weight.float().T


@torch.no_grad()
@without_autocast
def post_o_adjoint(value, gates, weight):
    x = (value.float() @ weight.float()).reshape(gates.shape) * gates.float()
    return x.transpose(0, 1)


@torch.no_grad()
@without_autocast
def post_o_cg(attentions, targets, gates, weight, ridge=1e-4):
    """Shared all-head X; mean over two views and P rows, plus ridge||X||²."""
    require(
        len(attentions) == len(targets) == len(gates) == 2 and ridge > 0,
        "Two views and positive ridge required",
    )
    a, e = [x.float() for x in attentions], [x.float() for x in targets]
    p = a[0].shape[1]
    require(
        p > 0
        and all(x.shape == a[0].shape for x in a)
        and all(x.shape == e[0].shape for x in e),
        "Shared-fit geometry mismatch",
    )

    def adjoint(y, matrix, gate):
        return matrix.transpose(-1, -2) @ post_o_adjoint(y, gate, weight)

    def normal(x):
        return (
            sum(
                adjoint(post_o_map(matrix @ x, gate, weight), matrix, gate)
                for matrix, gate in zip(a, gates)
            )
            / (2 * p)
            + ridge * x
        )

    rhs = sum(
        adjoint(post_o_map(target, gate, weight), matrix, gate)
        for matrix, target, gate in zip(a, e, gates)
    ) / (2 * p)
    require(bool(torch.isfinite(rhs).all()), "Nonfinite CG right side")
    x = torch.zeros_like(rhs)
    residual = rhs.clone()
    direction = residual.clone()
    squared = residual.square().sum()
    initial = squared.sqrt()
    iterations = 0
    if initial > 0:
        for step in range(CG_ITERATIONS):
            product = normal(direction)
            denominator = (direction * product).sum()
            require(
                bool(torch.isfinite(denominator)) and denominator > 0,
                "Nonpositive/nonfinite CG curvature",
            )
            alpha = squared / denominator
            x = x + alpha * direction
            residual = residual - alpha * product
            updated = residual.square().sum()
            iterations = step + 1
            require(bool(torch.isfinite(updated)), "Nonfinite CG residual")
            if updated.sqrt() <= CG_RELATIVE_TOLERANCE * initial:
                squared = updated
                break
            direction = residual + (updated / squared) * direction
            squared = updated
    recursive_relative = float(squared.sqrt() / initial) if initial > 0 else 0.0
    true_residual = rhs - normal(x)
    require(
        bool(torch.isfinite(x).all()) and bool(torch.isfinite(true_residual).all()),
        "Nonfinite CG solution/residual",
    )
    relative = float(true_residual.norm() / initial) if initial > 0 else 0.0
    return x, dict(
        cg_iterations=iterations,
        cg_relative_residual=relative,
        cg_recursive_relative_residual=recursive_relative,
        cg_converged=relative <= CG_RELATIVE_TOLERANCE,
        cg_max_iterations=CG_ITERATIONS,
        cg_relative_tolerance=CG_RELATIVE_TOLERANCE,
        cg_zero_start=True,
    )


def mean_attention_scores(views, visual):
    require(len(views) == 2, "Two attention observations required")
    scores = torch.stack(
        [
            view["attention"].index_select(-1, visual).float().mean((0, 1))
            for view in views
        ]
    ).mean(0)
    require(bool(torch.isfinite(scores).all()), "Nonfinite attention scores")
    return scores


def select_tokens(scores, count):
    require(scores.ndim == 1 and 1 <= count <= len(scores), "Invalid selection size")
    # Stable ties prefer the earlier pool position; original order is retained.
    return scores.argsort(descending=True, stable=True)[:count].sort().values


class AttentionObserver:
    """Observe actual native backend entries; replace slot16 K/V only once."""

    def __init__(self, runner, state, method):
        self.rn, self.state, self.method = runner, state, method
        self.attn = runner.rec.L_module.layers[0].self_attn
        self.queries, self.visual = (
            query_rows(state, method.config.max_queries),
            state.visual_positions(),
        )
        self.history = self.keep = self.gate = None
        self.handles = []
        self.module = self.previous = self.proxy = None
        self.slot = None
        self.closed = False

    def install(self):
        self.module = importlib.import_module(type(self.attn).__module__)
        self.previous = self.module.ALL_ATTENTION_FUNCTIONS
        controller, previous = self, self.previous

        class Observer:
            def get_interface(self, *args, **kwargs):
                backend = previous.get_interface(*args, **kwargs)

                def invoke(layer, q, k, v, mask, **options):
                    if layer is controller.attn and controller.slot in (0, 16):
                        return controller.dispatch(backend, q, k, v, mask, options)
                    return backend(layer, q, k, v, mask, **options)

                return invoke

        self.proxy = Observer()
        self.module.ALL_ATTENTION_FUNCTIONS = self.proxy
        self.rn.stats[STATS_KEY]["observation_released"] = False

        def before(module, args, kwargs):
            self.slot = int(kwargs.get("cycle_offset", 0)) + int(module.layer_idx)
            self.gate = None

        def gate(module, args, output):
            if self.slot in (0, 16):
                self.gate = output

        self.handles = [
            self.attn.register_forward_pre_hook(before, with_kwargs=True),
            self.attn.gate_proj.register_forward_hook(gate),
        ]

    def close(self):
        if self.closed:
            return
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        if (
            self.module is not None
            and self.module.ALL_ATTENTION_FUNCTIONS is self.proxy
        ):
            self.module.ALL_ATTENTION_FUNCTIONS = self.previous
        self.history = self.gate = self.state = self.queries = self.visual = None
        self.rn.stats[STATS_KEY]["observation_released"] = True
        self.rn = None
        self.closed = True

    @torch.no_grad()
    def dispatch(self, backend, q, k, v, mask, options):
        require(
            q.shape[-2] == self.state.length
            and k.shape == v.shape
            and k.shape[-2] == self.state.length,
            "Expected one original prefix at observed calls",
        )
        entry = self.rn.cache.layers[self.slot]
        require(
            entry.keys.data_ptr() == k.data_ptr()
            and entry.values.data_ptr() == v.data_ptr(),
            "Native cache slot/QKV mismatch",
        )
        sampled_q = q.index_select(-2, self.queries)
        visibility = native_visibility(self.attn, q, k, mask, options)
        small_mask = sampled_mask(visibility, self.queries, q.shape[-2])
        if self.slot == 0:
            self.history = dict(
                q=sampled_q.detach(),
                k=k,
                v=v,
                mask=small_mask,
                scaling=float(options["scaling"]),
            )
            result = backend(self.attn, q, k, v, mask, **options)
            require(self.gate is not None, "Missing first-call gate")
            self.history["gates"] = (
                self.gate[0, self.queries]
                .reshape(len(self.queries), q.shape[1], q.shape[-1])
                .sigmoid()
                .float()
            )
            return result
        planned = self.plan(q, k, v, visibility, options)
        new_k, new_v, new_mask = planned["k"], planned["v"], planned["mask"]
        entry.keys, entry.values = new_k, new_v
        self.keep = planned["keep"]
        self.rn.stats[STATS_KEY].update(planned["stats"])
        used_options = dict(options, is_causal=False)
        result = backend(self.attn, q, new_k, new_v, new_mask, **used_options)
        return result

    @torch.no_grad()
    @without_autocast
    def plan(self, q, k, v, mask, options):
        require(
            self.history is not None and self.keep is None and self.gate is not None,
            "Unpaired or repeated second observation",
        )
        history = self.history
        views = [
            readout(
                history["q"],
                history["k"],
                history["v"],
                history["mask"],
                history["scaling"],
            ),
            readout(
                q.index_select(-2, self.queries),
                k,
                v,
                sampled_mask(mask, self.queries, q.shape[-2]),
                options["scaling"],
            ),
        ]
        gates = [
            history["gates"],
            self.gate[0, self.queries]
            .reshape(len(self.queries), q.shape[1], q.shape[-1])
            .sigmoid()
            .float(),
        ]
        weight = self.attn.o_proj.weight.float()
        scores = mean_attention_scores(views, self.visual)
        keep = select_tokens(scores, self.method.k1)
        rows = self.state.keep_index(keep)
        local_visual = torch.searchsorted(rows, self.visual[keep])
        new_k, new_v = k.index_select(-2, rows), v.index_select(-2, rows)

        a, error = deleted_targets(views, rows, local_visual)
        correction, solver = self.method.solve(
            a, error, gates, weight, self.method.config.ridge
        )
        gamma = correction_scale(a[1], correction, error[1], gates[1], weight)
        updated = (new_v[0, :, local_visual].float() + gamma * correction).to(
            new_v.dtype
        )
        require(
            torch.isfinite(updated).all(), "Correction overflows the native value dtype"
        )
        new_v[0, :, local_visual] = updated
        stats = dict(
            solver,
            committed=True,
            fitted_slot=16,
            gamma=float(gamma),
            selected_indices=self.state.vidx[self.visual[keep]].tolist(),
        )
        return dict(
            k=new_k,
            v=new_v,
            mask=mask.index_select(-1, rows),
            rows=rows,
            keep=keep,
            correction=correction,
            gamma=gamma,
            stats=stats,
        )


class LoopZip:
    needs_encoder_attention = True

    def __init__(self, config, solve=post_o_cg):
        self.config = config
        self.solve = solve
        self.controller = None

    def close(self):
        if self.controller is not None:
            self.controller.close()
            self.controller = None

    def reset(self):
        self.close()
        self.k0 = self.k1 = None

    def pre_llm(self, ctx):
        self.target, self.k0, self.k1 = schedule(ctx.n, self.config.retention, 128, 17)
        return aggregate(ctx, self.k0, self.config.dominant_fraction)

    def on_cycle_start(self, runner, state, cycle):
        if cycle == 0:
            runner.stats[STATS_KEY] = dict(
                target=self.target,
                k0=self.k0,
                k1=self.k1,
                committed=False,
                gathered=False,
                observation_released=True,
            )

    def on_layer(self, runner, state, invocation, layer):
        if self.k1 == self.k0:
            return None
        call = runner.layer_call(invocation, layer)
        if call == 0:
            require(
                (runner.H, runner.L, runner.nls) == (2, 3, 16),
                "LoopVL must use the H2L3 schedule",
            )
            self.controller = AttentionObserver(runner, state, self)
            self.controller.install()
        if call == 17:
            require(
                self.controller is not None and self.controller.keep is not None,
                "The second invocation did not finalize token selection",
            )
            state = state.keep_visual(self.controller.keep)
            runner.stats[STATS_KEY]["gathered"] = True
            self.close()
            return state
        return None
