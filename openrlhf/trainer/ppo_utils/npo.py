"""Nesterov Policy Optimization (NPO).

Per response token, with sampler ``mu``, policy ``pi`` and anchor ``phi``:

    h    = log(pi / phi)(a) + KL(mu || pi) - KL(mu || phi)
    loss = -A * h + Var_{v ~ mu}[log(pi / phi)(v)] / 2            (mean over response tokens)

The KL terms and the variance are taken on the sampler's recorded partition of the vocabulary: its
top-k tokens (``--rollout.topk_logprobs``) plus one bucket for the rest. A slow FP32 average ``m``
of the local parameter shards is kept on CPU and updated after every finite optimizer step of
``theta``; before each batch's anchor forward, the actor's weights are temporarily swapped to the
Nesterov lookahead anchor ``phi`` so policy and anchor run through the exact same forward path:

    m   <- beta * m + (1 - beta) * theta
    phi <- alpha * theta + (1 - alpha) * m

Select it with ``--actor.policy_loss_type npo``; see ``examples/scripts/train_npo_ray_agent_async.sh``.
"""

import math
import os
from contextlib import contextmanager
from typing import Dict, Optional

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

# Rows per chunk of the full-vocabulary workspace; recomputed in backward instead of stored.
CHUNK_SIZE = 256


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying HF/nn.Module beneath Actor and DeepSpeedEngine wrappers."""
    while True:
        if hasattr(model, "model") and isinstance(getattr(model, "model"), torch.nn.Module) and not hasattr(
            model, "config"
        ):
            model = model.model
        elif hasattr(model, "module") and isinstance(getattr(model, "module"), torch.nn.Module):
            model = model.module
        else:
            return model


def _local_shard(param: torch.nn.Parameter) -> torch.Tensor:
    """Local tensor backing ``param`` (DTensor local shard or ``param.data``)."""
    data = param.data
    return getattr(data, "_local_tensor", data)


@torch.no_grad()
def init_slow_average(policy: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Snapshot the initial policy shards into CPU FP32 as ``m_0 = theta_0``."""
    raw = unwrap_model(policy)
    return {
        name: _local_shard(param).detach().to(device="cpu", dtype=torch.float32, copy=True)
        for name, param in raw.named_parameters()
    }


@torch.no_grad()
def update_slow_average(policy: torch.nn.Module, slow: Dict[str, torch.Tensor], beta: float) -> None:
    """Advance the CPU FP32 slow average ``m <- beta * m + (1 - beta) * theta`` after an optimizer step."""
    raw = unwrap_model(policy)
    for name, param in raw.named_parameters():
        theta = _local_shard(param).detach().to(device="cpu", dtype=torch.float32)
        if name not in slow:
            slow[name] = theta.clone()
        slow[name].mul_(beta).add_(theta, alpha=1.0 - beta)


def _gather_errors(error: Optional[str]) -> list[str]:
    if dist.is_available() and dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
        return [err for err in errors if err is not None]
    return [error] if error is not None else []


def save_slow_average(slow: Dict[str, torch.Tensor], local_path: str, rank: int) -> None:
    """Atomically write every rank's FP32 slow-average shard; abort cleanly without partial overwrites."""
    path = os.path.join(local_path, f"npo_slow_rank_{rank}.pt")
    tmp_path = f"{path}.tmp"
    error = None
    try:
        os.makedirs(local_path, exist_ok=True)
        torch.save(slow, tmp_path)
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    failed = _gather_errors(error)
    if failed:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise RuntimeError("Failed to save NPO slow average: " + "; ".join(failed))
    replace_error = None
    try:
        os.replace(tmp_path, path)
    except Exception as exc:
        replace_error = f"rank {rank}: {type(exc).__name__}: {exc}"
    replace_failed = _gather_errors(replace_error)
    if replace_failed:
        raise RuntimeError("Failed to publish NPO slow average: " + "; ".join(replace_failed))


def load_slow_average(policy: torch.nn.Module, local_path: str, rank: int) -> Optional[Dict[str, torch.Tensor]]:
    """Load and validate this rank's slow-average shard, or return None if every rank lacks one.

    Raises RuntimeError on partial presence (some ranks missing a shard) or key/shape/dtype mismatch.
    """
    path = os.path.join(local_path, f"npo_slow_rank_{rank}.pt")
    exists = os.path.exists(path)
    if dist.is_available() and dist.is_initialized():
        flags = [None] * dist.get_world_size()
        dist.all_gather_object(flags, exists)
        if any(flags) and not all(flags):
            missing = [r for r, ok in enumerate(flags) if not ok]
            raise RuntimeError(f"Incomplete NPO slow-average checkpoint in {local_path!r}: missing ranks {missing}.")
    if not exists:
        return None
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    raw = unwrap_model(policy)
    expected = {name: _local_shard(param).shape for name, param in raw.named_parameters()}
    if not isinstance(loaded, dict) or set(loaded.keys()) != set(expected.keys()):
        raise RuntimeError(f"NPO slow-average keys in {path!r} do not match the policy parameters.")
    for name, shape in expected.items():
        tensor = loaded[name]
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32 or tensor.shape != shape:
            raise RuntimeError(
                f"NPO slow-average mismatch for {name} in {path!r}: "
                f"expected FP32 {shape}, got {getattr(tensor, 'dtype', type(tensor))} {getattr(tensor, 'shape', None)}."
            )
    return loaded


def _write_param(param: torch.nn.Parameter, value: torch.Tensor) -> None:
    """Write ``value`` into ``param``'s local shard."""
    local = _local_shard(param)
    if local.shape != value.shape:
        raise RuntimeError(f"NPO shard shape mismatch: expected {value.shape}, got {local.shape}.")
    local.copy_(value.to(dtype=local.dtype))


@contextmanager
def anchor_weights(policy: torch.nn.Module, slow: Dict[str, torch.Tensor], alpha: float):
    """Temporarily replace ``policy``'s local shards with ``phi = alpha * theta + (1 - alpha) * m``."""
    raw = unwrap_model(policy)
    saved: Dict[str, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for name, param in raw.named_parameters():
                if name not in slow:
                    continue
                local = _local_shard(param)
                if local.shape != slow[name].shape:
                    raise RuntimeError(
                        f"NPO anchor shard shape mismatch on {name}: expected {slow[name].shape}, got {local.shape}."
                    )
                saved[name] = local.detach().to(device="cpu", copy=True)
                theta_fp32 = saved[name].to(dtype=torch.float32)
                phi = slow[name].mul(1.0 - alpha).add(theta_fp32, alpha=alpha)
                _write_param(param, phi)
        yield
    finally:
        with torch.no_grad():
            for name, param in raw.named_parameters():
                if name in saved:
                    _write_param(param, saved[name])


def validate_no_dropout(module: torch.nn.Module) -> None:
    """The policy (train mode) and the anchor (eval mode) must be the same function of their weights."""
    raw = unwrap_model(module)
    for path, child in raw.named_modules():
        if isinstance(child, torch.nn.modules.dropout._DropoutNd) and child.p != 0:
            raise ValueError(f"NPO requires zero dropout: {path}.p={child.p}.")
        for name, value in vars(child).items():  # functional dropout driven by a numeric attribute
            if "dropout" in name and isinstance(value, (float, int)) and value != 0:
                raise ValueError(f"NPO requires zero dropout: {path}.{name}={value}.")


def validate_npo_config(args) -> None:
    """Fail fast at startup if NPO is selected with incompatible or incomplete settings."""
    if args.actor.policy_loss_type != "npo":
        return

    errors = []
    if not (0.0 < args.actor.npo_beta < 1.0):
        errors.append(f"--actor.npo_beta must be in (0, 1), got {args.actor.npo_beta}")
    if not (0.0 < args.actor.npo_alpha < 1.0):
        errors.append(f"--actor.npo_alpha must be in (0, 1), got {args.actor.npo_alpha}")
    topk = getattr(args.rollout, "topk_logprobs", 0)
    sc_topk = getattr(args.algo.advantage, "score_centering_top_k", 0)
    if sc_topk:
        errors.append(
            f"NPO is incompatible with --algo.advantage.score_centering_top_k={sc_topk}; "
            "use --rollout.topk_logprobs for NPO's top-k sampler logprobs"
        )
    if topk < 2:
        errors.append("--rollout.topk_logprobs must be >= 2 (e.g., 128) for NPO")
    if args.rollout.top_p != 1.0 or not (math.isfinite(args.rollout.temperature) and args.rollout.temperature > 0):
        errors.append(
            f"NPO requires --rollout.top_p 1.0 and finite --rollout.temperature > 0, "
            f"got top_p={args.rollout.top_p}, temperature={args.rollout.temperature}"
        )
    if args.actor.loss_agg_mode != "token-mean":
        errors.append(f"NPO requires --actor.loss_agg_mode token-mean, got {args.actor.loss_agg_mode!r}")
    if args.train.max_epochs != 1:
        errors.append(f"NPO requires --train.max_epochs 1, got {args.train.max_epochs}")
    if args.algo.kl.init_coef != 0 or args.algo.kl.use_loss:
        errors.append(
            "NPO regularizes via its moving anchor; disable extra KL (--algo.kl.init_coef 0 and no --algo.kl.use_loss)"
        )
    if args.actor.entropy_coef is not None and args.actor.entropy_coef != 0:
        errors.append(f"NPO does not support an entropy penalty; got --actor.entropy_coef {args.actor.entropy_coef}")
    if args.algo.advantage.is_correction_level != "off":
        errors.append(
            f"NPO is ratio-free and incompatible with --algo.advantage.is_correction_level={args.algo.advantage.is_correction_level}"
        )
    if args.ds.zero_stage > 2:
        errors.append(f"NPO currently supports DeepSpeed ZeRO stage <= 2, got --ds.zero_stage {args.ds.zero_stage}")
    if args.ds.use_liger_kernel:
        errors.append("NPO requires full logits and is incompatible with --ds.use_liger_kernel")
    if getattr(args.ds, "load_in_4bit", False):
        errors.append("NPO does not support --ds.load_in_4bit")
    if args.ds.lora.rank > 0:
        errors.append("NPO currently supports full fine-tuning only (--ds.lora.rank 0)")
    if args.ds.ring_attn_size > 1:
        errors.append("NPO does not currently support --ds.ring_attn_size > 1")
    if args.ds.tensor_parallel_size > 1:
        errors.append("NPO does not currently support --ds.tensor_parallel_size > 1")
    if args.vllm.num_engines is None or args.vllm.num_engines <= 0:
        errors.append("NPO requires vLLM rollout engines (--vllm.num_engines > 0) for top-k sampler logprobs")

    if errors:
        raise ValueError("Invalid NPO configuration:\n  - " + "\n  - ".join(errors))


def _partition_stats(logits, ids, log_mu, mu_tail, sampled_ids, anchor_head=None, anchor_tail=None):
    """Statistics of one chunk of rows on the partition {head tokens, tail bucket} of the sampler.

    The full-vocabulary workspace is FP32 (or wider); the reductions are accumulated in FP64. The
    tail of the model is a logsumexp over its tail logits, so that a small tail is not lost.
    """
    work = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    work = work - work.max(-1, keepdim=True).values.detach()
    log_z = work.logsumexp(-1).double()
    head = work.gather(-1, ids).double() - log_z.unsqueeze(-1)
    sampled = work.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1).double() - log_z
    has_tail = mu_tail > 0
    if ids.shape[-1] == work.shape[-1]:  # the head is the whole vocabulary: no tail
        log_tail = torch.zeros_like(log_z)
    else:
        # Rows with zero sampler tail mass do not use the tail; give them finite dummy logits
        # before logsumexp so all-(-inf) tail logits cannot produce NaN gradients in backward.
        tail_work = torch.where(has_tail.unsqueeze(-1), work.scatter(-1, ids, float("-inf")), 0.0)
        log_tail = torch.where(has_tail, tail_work.logsumexp(-1).double() - log_z, 0.0)

    w_head, w_tail = log_mu.exp(), mu_tail
    has_head = w_head > 0
    # KL(mu || model); categories without sampler mass contribute zero
    kl = (w_head * torch.where(has_head, log_mu - head, 0.0)).sum(-1)
    kl = kl + w_tail * torch.where(has_tail, w_tail.clamp_min(torch.finfo(torch.float64).tiny).log() - log_tail, 0.0)
    if anchor_head is None:
        return sampled, kl, head.float(), log_tail.float()

    # Var_{v ~ mu}[log model(v) - log anchor(v)]
    d_head = torch.where(has_head, head - anchor_head.double(), 0.0)
    d_tail = torch.where(has_tail, log_tail - anchor_tail.double(), 0.0)
    mean = (w_head * d_head).sum(-1) + w_tail * d_tail
    var = (w_head * torch.where(has_head, d_head - mean.unsqueeze(-1), 0.0).square()).sum(-1)
    var = var + w_tail * torch.where(has_tail, d_tail - mean, 0.0).square()
    return sampled, kl, var


def partition_statistics(
    logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_log_probs: torch.Tensor,
    sampled_ids: torch.Tensor,
    support_complete: Optional[torch.Tensor] = None,
    anchor_head_log_probs: Optional[torch.Tensor] = None,
    anchor_tail_log_prob: Optional[torch.Tensor] = None,
    chunk_size: int = CHUNK_SIZE,
) -> Dict[str, torch.Tensor]:
    """Sampled-token log-probability, KL to the sampler and NPO variance of a model, per row.

    Args:
        logits: Model logits, shape (N, V), with or without gradient.
        topk_ids: Sampler head token ids, shape (N, K), unique per row.
        topk_log_probs: Sampler log-probabilities of ``topk_ids``, shape (N, K); -inf is allowed.
        sampled_ids: The token each row predicts, shape (N,).
        support_complete: Rows whose head holds all of the sampler's mass, shape (N,), bool.
        anchor_head_log_probs: Anchor log-probabilities of ``topk_ids``, shape (N, K).
        anchor_tail_log_prob: Anchor log-probability of the tail bucket, shape (N,).

    Returns:
        ``log_probs`` and ``kl`` (FP64, shape (N,)). With the anchor, ``var`` (FP64, shape (N,));
        without it, ``head_log_probs`` (N, K) and ``tail_log_prob`` (N,) of the model in FP32,
        which is what a later call takes as the anchor.
    """
    n, vocab = logits.shape
    if topk_ids.shape != topk_log_probs.shape or topk_ids.shape[0] != n or not 0 < topk_ids.shape[1] <= vocab:
        raise ValueError("NPO needs logits (N, V) and sampler heads (N, K) with K <= V.")
    ids, sampled_ids = topk_ids.long(), sampled_ids.long()
    log_mu = topk_log_probs.detach().double()
    log_mass = log_mu.logsumexp(-1)
    if not torch.isfinite(log_mass).all() or (log_mass > math.log1p(1e-4)).any():
        raise ValueError("The sampler head must have positive probability mass, at most one.")
    # A head that holds the whole mass is normalized (recorded FP32 probabilities sum to about one).
    whole = log_mass > 0
    if topk_ids.shape[1] == vocab:
        whole = torch.ones_like(whole)
    elif support_complete is not None:
        whole = whole | support_complete.bool()
    log_mu = log_mu - torch.where(whole, log_mass, 0.0).unsqueeze(-1)
    mu_tail = torch.where(whole, 0.0, -torch.expm1(log_mass))

    with_anchor = anchor_head_log_probs is not None
    outputs = []
    if n > 0:
        tensors = [logits, ids, log_mu, mu_tail, sampled_ids]
        if with_anchor:
            tensors += [anchor_head_log_probs.detach(), anchor_tail_log_prob.detach()]
        chunks = zip(*(t.split(chunk_size, dim=0) for t in tensors))
        for args in chunks:
            if torch.is_grad_enabled() and logits.requires_grad:
                outputs.append(checkpoint(_partition_stats, *args, use_reentrant=False))
            else:
                outputs.append(_partition_stats(*args))
    names = ("log_probs", "kl", "var") if with_anchor else ("log_probs", "kl", "head_log_probs", "tail_log_prob")
    if not outputs:
        zero = logits.sum(-1, dtype=torch.float64) * 0
        return {
            name: (
                zero.new_zeros((0, topk_ids.shape[1]), dtype=torch.float32)
                if name == "head_log_probs"
                else (zero.new_zeros((0,), dtype=torch.float32) if name == "tail_log_prob" else zero)
            )
            for name in names
        }
    return {name: torch.cat(values) for name, values in zip(names, zip(*outputs))}


def compute_npo_action_stats(
    logits: torch.Tensor,
    sequences: torch.Tensor,
    action_mask: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_log_probs: torch.Tensor,
    anchor_head_log_probs: Optional[torch.Tensor] = None,
    anchor_tail_log_prob: Optional[torch.Tensor] = None,
    chunk_size: int = CHUNK_SIZE,
) -> Dict[str, torch.Tensor]:
    """Run :func:`partition_statistics` over the active action positions of a padded ``(B, T, V)`` batch.

    ``logits`` has shape ``(B, T, V)`` (already temperature-scaled), ``sequences`` has shape ``(B, T)``,
    and ``action_mask`` / ``topk_ids`` / ``topk_log_probs`` are aligned with ``sequences[:, 1:]``
    (shape ``(B, A)`` or ``(B, A, K)`` where ``A <= T - 1``). Only positions with ``action_mask`` True
    are evaluated so prompt and padding rows incur no full-vocabulary work.
    """
    if logits.ndim == 4 and logits.shape[2] == 1:
        logits = logits.squeeze(2)
    action_len = action_mask.shape[1]
    action_logits = logits[:, :-1, :][:, -action_len:, :]  # (B, A, V)
    sampled_ids = sequences[:, 1:][:, -action_len:]  # (B, A)
    mask = action_mask.bool()
    active_logits = action_logits[mask]  # (N_act, V)
    active_ids = topk_ids[mask]  # (N_act, K)
    active_log_mu = topk_log_probs[mask]  # (N_act, K)
    active_sampled = sampled_ids[mask]  # (N_act,)

    with_anchor = anchor_head_log_probs is not None
    if with_anchor:
        active_anchor_head = anchor_head_log_probs[mask]
        active_anchor_tail = anchor_tail_log_prob[mask]
    else:
        active_anchor_head = None
        active_anchor_tail = None

    stats = partition_statistics(
        active_logits,
        active_ids,
        active_log_mu,
        active_sampled,
        anchor_head_log_probs=active_anchor_head,
        anchor_tail_log_prob=active_anchor_tail,
        chunk_size=chunk_size,
    )

    out: Dict[str, torch.Tensor] = {}
    bsz, alen = mask.shape
    k = topk_ids.shape[-1]
    for name, value in stats.items():
        if name == "head_log_probs":
            buf = value.new_zeros((bsz, alen, k))
        else:
            buf = value.new_zeros((bsz, alen))
        buf[mask] = value
        out[name] = buf
    return out


def compute_npo_loss(
    policy_log_probs: torch.Tensor,
    policy_kl: torch.Tensor,
    policy_var: torch.Tensor,
    anchor_log_probs: torch.Tensor,
    anchor_kl: torch.Tensor,
    advantages: torch.Tensor,
    action_mask: torch.Tensor,
    dp_size: int = 1,
    batch_num_tokens: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute the NPO scalar token-mean loss and diagnostic metrics.

    ``policy_log_probs``, ``policy_kl``, ``policy_var`` are FP64 tensors from
    :func:`compute_npo_action_stats` carrying gradients into the policy logits.
    """
    mask = action_mask.bool()
    log_ratio = policy_log_probs.double() - anchor_log_probs.double()
    kl = policy_kl.double()
    ref_kl = anchor_kl.double()
    var = policy_var.double()
    adv = advantages.double()

    h = log_ratio + kl - ref_kl
    token_loss = torch.where(mask, -adv * h + var / 2.0, 0.0)
    if not torch.isfinite(token_loss).all():
        raise ValueError("The NPO loss is not finite on a response token.")

    mask_f = mask.double()
    if batch_num_tokens is None:
        denom = mask_f.sum().clamp_min(1.0)
        scale = 1.0
    else:
        denom = batch_num_tokens.to(device=token_loss.device, dtype=torch.float64).clamp_min(1.0)
        scale = float(dp_size)

    loss = (token_loss.sum() / denom) * scale

    local_denom = mask_f.sum().clamp_min(1.0)
    metrics = {}
    for name, value in (
        ("npo_var", var),
        ("npo_kl", kl),
        ("npo_anchor_kl", ref_kl),
        ("npo_log_ratio", log_ratio),
        ("npo_log_ratio_abs", log_ratio.abs()),
    ):
        metrics[name] = ((value.detach() * mask_f).sum() / local_denom).float()

    return loss.float(), metrics


def blend_anchor_stats(
    policy_stats: Dict[str, torch.Tensor],
    slow_stats: Dict[str, torch.Tensor],
    alpha: float,
    keys: tuple[str, ...] = ("log_probs", "kl", "head_log_probs", "tail_log_prob"),
) -> Dict[str, torch.Tensor]:
    """Geometric interpolation on the sampler partition ``{top-k, tail}`` in FP64."""
    for key in keys:
        if (key in policy_stats) != (key in slow_stats):
            raise KeyError(f"Asymmetric NPO anchor key {key!r}: policy={key in policy_stats}, slow={key in slow_stats}.")
    out = dict(slow_stats)
    for key in keys:
        if key in policy_stats:
            p_val, s_val = policy_stats[key], slow_stats[key]
            blended = alpha * p_val.double() + (1.0 - alpha) * s_val.double()
            out[key] = blended.to(dtype=s_val.dtype)
    return out


def anchor_forward(
    actor: torch.nn.Module,
    npo_slow: Dict[str, torch.Tensor],
    alpha: float,
    sequences: torch.Tensor,
    action_mask: torch.Tensor,
    attention_mask: torch.Tensor,
    rollout_top_ids: Optional[torch.Tensor],
    rollout_top_log_probs: Optional[torch.Tensor],
    ring_attn_group=None,
    mm_inputs: Optional[Dict[str, torch.Tensor]] = None,
    anchor_mode: str = "param",
) -> Dict[str, torch.Tensor]:
    """Evaluate the NPO moving anchor on a batch and return CPU partition statistics.

    ``rollout_top_ids`` / ``rollout_top_log_probs`` arrive in Experience's sequence-last
    ``(B, K, A)`` layout; ``npo_ref_head_log_probs`` is returned in the same ``(B, K, A)`` layout.
    """
    if rollout_top_ids is None or rollout_top_log_probs is None:
        raise RuntimeError("NPO anchor forward requires rollout_top_ids and rollout_top_log_probs.")
    if anchor_mode not in ("param", "dist"):
        raise ValueError(f"anchor_mode must be 'param' or 'dist', got {anchor_mode!r}.")
    device = next(actor.parameters()).device

    def _run_stats():
        output = actor(
            sequences.to(device),
            action_mask=None,
            attention_mask=attention_mask.to(device),
            return_output=True,
            allgather_logits=True,
            ring_attn_group=ring_attn_group,
            **(mm_inputs or {}),
        )
        return compute_npo_action_stats(
            output["logits"],
            sequences.to(device),
            action_mask.to(device),
            rollout_top_ids.permute(0, 2, 1).to(device),
            rollout_top_log_probs.permute(0, 2, 1).to(device),
        )

    with torch.no_grad():
        if anchor_mode == "dist":
            policy_stats = _run_stats()
            with anchor_weights(actor, npo_slow, 0.0):
                slow_stats = _run_stats()
            stats = blend_anchor_stats(policy_stats, slow_stats, alpha)
            del policy_stats, slow_stats
        else:
            with anchor_weights(actor, npo_slow, alpha):
                stats = _run_stats()
    return {
        "log_probs": stats["log_probs"].float().to("cpu"),
        "npo_ref_kl": stats["kl"].float().to("cpu"),
        "npo_ref_head_log_probs": stats["head_log_probs"].permute(0, 2, 1).contiguous().to("cpu"),
        "npo_ref_tail_log_prob": stats["tail_log_prob"].to("cpu"),
    }
