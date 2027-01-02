"""CPU unit tests for Nesterov Policy Optimization (NPO)."""

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _load_npo_module():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "_openrlhf_npo_test", root / "openrlhf" / "trainer" / "ppo_utils" / "npo.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


npo = _load_npo_module()

VOCAB, K = 11, 4


def _sampler_head(logits, k=K):
    """Top-k head of a sampler with these logits."""
    log_probs = torch.log_softmax(logits.double(), -1)
    values, ids = log_probs.topk(k, -1)
    return ids, values.float()


def _reference(logits, anchor_logits, ids, log_mu, sampled):
    """Direct FP64 enumeration of the partition {head tokens, tail}."""
    out = []
    for row in range(logits.shape[0]):
        mu = log_mu[row].double().exp()
        tail_ids = [v for v in range(VOCAB) if v not in ids[row].tolist()]
        mu = torch.cat([mu, (1 - mu.sum()).reshape(1)])

        def partition(row_logits, head=ids[row], tail=tail_ids):
            p = torch.softmax(row_logits.double(), -1)
            return torch.cat([p[head], p[tail].sum().reshape(1)]).log()

        pi, phi = partition(logits[row]), partition(anchor_logits[row])
        kl_pi, kl_phi = (mu * (mu.log() - pi)).sum(), (mu * (mu.log() - phi)).sum()
        d = pi - phi
        var = (mu * (d - (mu * d).sum()) ** 2).sum()
        log_ratio = (torch.log_softmax(logits[row].double(), -1) - torch.log_softmax(anchor_logits[row].double(), -1))[
            sampled[row]
        ]
        out.append((log_ratio + kl_pi - kl_phi, var))
    return torch.stack([h for h, _ in out]), torch.stack([v for _, v in out])


def test_partition_statistics_match_direct_enumeration_and_backpropagate():
    torch.manual_seed(0)
    n = 9
    sampler, anchor_logits = torch.randn(n, VOCAB), torch.randn(n, VOCAB)
    logits = torch.randn(n, VOCAB, dtype=torch.float64, requires_grad=True)
    ids, log_mu = _sampler_head(sampler)
    sampled = torch.randint(0, VOCAB, (n,))

    anchor = npo.partition_statistics(anchor_logits, ids, log_mu, sampled)
    assert anchor["head_log_probs"].shape == (n, K) and not anchor["kl"].requires_grad
    # Two rows per chunk: result does not depend on chunking.
    policy = npo.partition_statistics(
        logits, ids, log_mu, sampled, None, anchor["head_log_probs"].double(), anchor["tail_log_prob"].double(), 2
    )
    h = policy["log_probs"] - anchor["log_probs"] + policy["kl"] - anchor["kl"]
    h_ref, var_ref = _reference(logits, anchor_logits.double(), ids, log_mu, sampled)
    torch.testing.assert_close(h, h_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(policy["var"], var_ref, atol=1e-5, rtol=1e-5)
    assert (policy["var"] >= 0).all() and (policy["kl"] >= -1e-9).all()

    advantages = torch.randn(n, dtype=torch.float64)
    (grad,) = torch.autograd.grad((-advantages * h + policy["var"] / 2).sum(), logits)
    (grad_ref,) = torch.autograd.grad((-advantages * h_ref + var_ref / 2).sum(), logits)
    torch.testing.assert_close(grad, grad_ref, atol=1e-6, rtol=1e-5)


def test_policy_at_the_anchor_has_zero_variance_and_plain_policy_gradient():
    torch.manual_seed(1)
    logits = torch.randn(5, VOCAB, dtype=torch.float64, requires_grad=True)
    ids, log_mu = _sampler_head(torch.randn(5, VOCAB))
    sampled = ids[:, 0]
    anchor = npo.partition_statistics(logits.detach(), ids, log_mu, sampled)
    policy = npo.partition_statistics(
        logits, ids, log_mu, sampled, None, anchor["head_log_probs"].double(), anchor["tail_log_prob"].double()
    )
    torch.testing.assert_close(policy["var"], torch.zeros(5, dtype=torch.float64), atol=1e-12, rtol=0)
    (grad_var,) = torch.autograd.grad(policy["var"].sum(), logits, retain_graph=True)
    torch.testing.assert_close(grad_var, torch.zeros_like(grad_var), atol=1e-5, rtol=0)
    (grad_h,) = torch.autograd.grad((policy["log_probs"] + policy["kl"]).sum(), logits)
    assert torch.isfinite(grad_h).all() and grad_h.abs().sum() > 0


def test_full_and_complete_heads_have_no_tail():
    torch.manual_seed(2)
    logits = torch.randn(3, VOCAB)
    ids, log_mu = _sampler_head(torch.randn(3, VOCAB), k=VOCAB)
    full = npo.partition_statistics(logits, ids, log_mu, ids[:, 0])
    expected = (log_mu.double().exp() * (log_mu.double() - torch.log_softmax(logits.double(), -1).gather(-1, ids))).sum(
        -1
    )
    torch.testing.assert_close(full["kl"], expected, atol=1e-5, rtol=1e-5)
    # Truncated sampler (top-k sampling) whose head carries all of its mass.
    ids, log_mu = _sampler_head(torch.randn(3, VOCAB))
    log_mu = log_mu - log_mu.double().logsumexp(-1, keepdim=True).float()
    complete = npo.partition_statistics(logits, ids, log_mu, ids[:, 0], torch.ones(3, dtype=torch.bool))
    assert torch.isfinite(complete["kl"]).all() and torch.isfinite(complete["tail_log_prob"]).all()
    with pytest.raises(ValueError, match="at most one"):
        npo.partition_statistics(logits, ids, log_mu + 0.1, ids[:, 0])


def test_zero_tail_with_neg_inf_tail_logits_has_finite_grad():
    logits = torch.tensor([[2.0, 1.0, float("-inf")]], dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([[0, 1]])
    log_mu = torch.tensor([[math.log(0.50003), math.log(0.50002)]], dtype=torch.float32)  # 1e-4 tol
    sampled = torch.tensor([0])
    anchor = npo.partition_statistics(logits.detach(), ids, log_mu, sampled, support_complete=torch.tensor([True]))
    policy = npo.partition_statistics(
        logits,
        ids,
        log_mu,
        sampled,
        support_complete=torch.tensor([True]),
        anchor_head_log_probs=anchor["head_log_probs"],
        anchor_tail_log_prob=anchor["tail_log_prob"],
    )
    assert anchor["tail_log_prob"].item() == 0.0
    (grad,) = torch.autograd.grad((policy["log_probs"] + policy["kl"] + policy["var"]).sum(), logits)
    assert torch.isfinite(grad).all() and grad[0, 2].item() == 0.0


def test_anchor_swap_follows_recursion_and_restores_policy():
    torch.manual_seed(3)
    policy = torch.nn.Linear(3, 2).to(torch.bfloat16)
    beta, alpha = 0.9, 0.7
    slow = npo.init_slow_average(policy)
    m = {k: v.detach().float().clone() for k, v in policy.named_parameters()}
    for _ in range(5):
        with torch.no_grad():
            for p in policy.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        npo.update_slow_average(policy, slow, beta)
        before = {k: v.detach().clone() for k, v in policy.named_parameters()}
        with npo.anchor_weights(policy, slow, alpha):
            for name, param in policy.named_parameters():
                m[name] = beta * m[name] + (1 - beta) * before[name].float()
                expected = (alpha * before[name].float() + (1 - alpha) * m[name]).to(torch.bfloat16)
                torch.testing.assert_close(param.data, expected, atol=0, rtol=0)
        for name, param in policy.named_parameters():
            assert torch.equal(param.data, before[name])
    assert all(value.dtype == torch.float32 and value.device.type == "cpu" for value in slow.values())

    # Exceptions inside the context still restore theta.
    before = {k: v.detach().clone() for k, v in policy.named_parameters()}
    with pytest.raises(RuntimeError, match="boom"), npo.anchor_weights(policy, slow, alpha):
        raise RuntimeError("boom")
    for name, param in policy.named_parameters():
        assert torch.equal(param.data, before[name])

    with pytest.raises(ValueError, match="zero dropout"):
        npo.validate_no_dropout(torch.nn.Sequential(torch.nn.Dropout(0.1)))
    npo.validate_no_dropout(torch.nn.Sequential(torch.nn.Dropout(0.0), torch.nn.Linear(2, 2)))


def test_compute_npo_action_stats_and_loss_match_direct_reference():
    torch.manual_seed(7)
    bsz, seqlen = 2, 8
    action_len = seqlen - 1
    sequences = torch.randint(0, VOCAB, (bsz, seqlen))
    action_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 0],
        ],
        dtype=torch.bool,
    )
    sampler_logits = torch.randn(bsz, action_len, VOCAB)
    topk_ids, topk_log_probs = _sampler_head(sampler_logits.reshape(-1, VOCAB))
    topk_ids = topk_ids.reshape(bsz, action_len, K).to(torch.int32)
    topk_log_probs = topk_log_probs.reshape(bsz, action_len, K)

    anchor_logits = torch.randn(bsz, seqlen, VOCAB)
    policy_logits = torch.randn(bsz, seqlen, VOCAB, dtype=torch.float64, requires_grad=True)
    advantages = torch.tensor([[1.5] * action_len, [-0.5] * action_len])

    # 1. Anchor capture (no grad)
    with torch.no_grad():
        anchor_stats = npo.compute_npo_action_stats(
            anchor_logits, sequences, action_mask, topk_ids, topk_log_probs
        )
    assert set(anchor_stats) == {"log_probs", "kl", "head_log_probs", "tail_log_prob"}

    # Packed-sample path produces 4D logits (B, T, 1, V) from gather_and_pad_tensor.
    packed_stats = npo.compute_npo_action_stats(
        anchor_logits.unsqueeze(2), sequences, action_mask, topk_ids, topk_log_probs
    )
    for key in anchor_stats:
        torch.testing.assert_close(packed_stats[key], anchor_stats[key], atol=0, rtol=0)

    # 2. Policy forward & loss
    policy_stats = npo.compute_npo_action_stats(
        policy_logits,
        sequences,
        action_mask,
        topk_ids,
        topk_log_probs,
        anchor_head_log_probs=anchor_stats["head_log_probs"],
        anchor_tail_log_prob=anchor_stats["tail_log_prob"],
    )
    loss, metrics = npo.compute_npo_loss(
        policy_stats["log_probs"],
        policy_stats["kl"],
        policy_stats["var"],
        anchor_log_probs=anchor_stats["log_probs"],
        anchor_kl=anchor_stats["kl"],
        advantages=advantages,
        action_mask=action_mask,
    )

    # 3. Direct reference over active rows
    active_policy = policy_logits[:, :-1, :][action_mask]
    active_anchor = anchor_logits[:, :-1, :][action_mask].double()
    active_ids = topk_ids[action_mask].long()
    active_log_mu = topk_log_probs[action_mask]
    active_sampled = sequences[:, 1:][action_mask]
    active_adv = advantages[action_mask].double()
    h_ref, var_ref = _reference(active_policy, active_anchor, active_ids, active_log_mu, active_sampled)
    expected = (-active_adv * h_ref + var_ref / 2.0).mean()

    torch.testing.assert_close(loss.double(), expected, atol=1e-5, rtol=1e-5)
    (grad,) = torch.autograd.grad(loss, policy_logits, retain_graph=True)
    (grad_ref,) = torch.autograd.grad(expected, policy_logits)
    torch.testing.assert_close(grad.double(), grad_ref.double(), atol=1e-5, rtol=1e-4)
    assert math.isclose(metrics["npo_var"].item(), var_ref.mean().item(), rel_tol=1e-4, abs_tol=1e-6)
    assert {"npo_var", "npo_kl", "npo_anchor_kl", "npo_log_ratio", "npo_log_ratio_abs"} == set(metrics)


def _npo_args(**overrides):
    args = SimpleNamespace(
        actor=SimpleNamespace(
            policy_loss_type="npo",
            npo_beta=0.99,
            npo_alpha=0.9,
            loss_agg_mode="token-mean",
            entropy_coef=None,
        ),
        rollout=SimpleNamespace(topk_logprobs=128, top_p=1.0, temperature=1.0),
        train=SimpleNamespace(max_epochs=1),
        algo=SimpleNamespace(
            kl=SimpleNamespace(init_coef=0.0, use_loss=False),
            advantage=SimpleNamespace(is_correction_level="off", score_centering_top_k=0),
        ),
        ds=SimpleNamespace(
            zero_stage=2,
            use_liger_kernel=False,
            load_in_4bit=False,
            lora=SimpleNamespace(rank=0),
            ring_attn_size=1,
            tensor_parallel_size=1,
        ),
        vllm=SimpleNamespace(num_engines=4),
    )
    for dotted, value in overrides.items():
        node = args
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = getattr(node, p)
        setattr(node, parts[-1], value)
    return args


def test_validate_npo_config_checks_all_requirements():
    npo.validate_npo_config(_npo_args())
    # Non-NPO configs are untouched
    npo.validate_npo_config(_npo_args(**{"actor.policy_loss_type": "ppo", "rollout.topk_logprobs": 0}))

    for key, value, pattern in (
        ("actor.npo_beta", 0.0, "npo_beta"),
        ("actor.npo_beta", 1.0, "npo_beta"),
        ("actor.npo_alpha", 0.0, "npo_alpha"),
        ("actor.npo_alpha", 1.5, "npo_alpha"),
        ("rollout.topk_logprobs", 0, "topk_logprobs"),
        ("rollout.top_p", 0.9, "top_p"),
        ("rollout.temperature", 0.0, "temperature"),
        ("algo.advantage.score_centering_top_k", 32, "score_centering_top_k"),
        ("actor.loss_agg_mode", "seq-mean-token-mean", "token-mean"),
        ("train.max_epochs", 2, "max_epochs"),
        ("algo.kl.init_coef", 0.01, "KL"),
        ("algo.kl.use_loss", True, "KL"),
        ("actor.entropy_coef", 0.01, "entropy"),
        ("algo.advantage.is_correction_level", "token", "is_correction_level"),
        ("ds.zero_stage", 3, "zero_stage"),
        ("ds.use_liger_kernel", True, "use_liger_kernel"),
        ("ds.load_in_4bit", True, "load_in_4bit"),
        ("ds.lora.rank", 8, "lora"),
        ("ds.ring_attn_size", 2, "ring_attn_size"),
        ("ds.tensor_parallel_size", 2, "tensor_parallel_size"),
        ("vllm.num_engines", 0, "vllm"),
    ):
        with pytest.raises(ValueError, match=pattern):
            npo.validate_npo_config(_npo_args(**{key: value}))


def test_slow_average_checkpoint_roundtrip_and_validation(tmp_path):
    policy = torch.nn.Linear(3, 2)
    slow = npo.init_slow_average(policy)
    npo.save_slow_average(slow, str(tmp_path), rank=0)
    loaded = npo.load_slow_average(policy, str(tmp_path), rank=0)
    assert loaded is not None and all(torch.equal(loaded[k], slow[k]) for k in slow)
    assert npo.load_slow_average(policy, str(tmp_path / "missing"), rank=0) is None

    # Corrupt key set and dtype must raise rather than silently falling back.
    torch.save({"weight": slow["weight"]}, tmp_path / "npo_slow_rank_0.pt")
    with pytest.raises(RuntimeError, match="keys"):
        npo.load_slow_average(policy, str(tmp_path), rank=0)
    torch.save({k: v.to(torch.bfloat16) for k, v in slow.items()}, tmp_path / "npo_slow_rank_0.pt")
    with pytest.raises(RuntimeError, match="mismatch"):
        npo.load_slow_average(policy, str(tmp_path), rank=0)


def test_blend_anchor_stats_matches_param_interpolation_first_order():
    torch.manual_seed(42)
    alpha = 0.9
    eps = 1e-4
    x = torch.randn(6, 8, dtype=torch.float64)
    w_m = torch.randn(8, VOCAB, dtype=torch.float64)
    w_theta = w_m + eps * torch.randn_like(w_m)
    w_phi = alpha * w_theta + (1.0 - alpha) * w_m

    sampler_logits = torch.randn(6, VOCAB, dtype=torch.float64)
    ids, log_mu = _sampler_head(sampler_logits)
    sampled = torch.randint(0, VOCAB, (6,))
    adv = torch.randn(6, dtype=torch.float64)

    a_param = npo.partition_statistics(x @ w_phi, ids, log_mu, sampled)
    w_p1 = w_theta.clone().requires_grad_(True)
    s_param = npo.partition_statistics(
        x @ w_p1, ids, log_mu, sampled,
        anchor_head_log_probs=a_param["head_log_probs"],
        anchor_tail_log_prob=a_param["tail_log_prob"],
    )
    h_param = s_param["log_probs"] - a_param["log_probs"] + s_param["kl"] - a_param["kl"]
    (grad_param,) = torch.autograd.grad((-adv * h_param + 0.5 * s_param["var"]).mean(), w_p1)

    a_theta = npo.partition_statistics(x @ w_theta, ids, log_mu, sampled)
    a_slow = npo.partition_statistics(x @ w_m, ids, log_mu, sampled)
    a_dist = npo.blend_anchor_stats(a_theta, a_slow, alpha)
    w_p2 = w_theta.clone().requires_grad_(True)
    s_dist = npo.partition_statistics(
        x @ w_p2, ids, log_mu, sampled,
        anchor_head_log_probs=a_dist["head_log_probs"],
        anchor_tail_log_prob=a_dist["tail_log_prob"],
    )
    h_dist = s_dist["log_probs"] - a_dist["log_probs"] + s_dist["kl"] - a_dist["kl"]
    (grad_dist,) = torch.autograd.grad((-adv * h_dist + 0.5 * s_dist["var"]).mean(), w_p2)

    assert torch.allclose(h_dist, h_param, rtol=1e-3, atol=1e-8)
    assert torch.allclose(s_dist["var"], s_param["var"], rtol=1e-2, atol=1e-12)
    assert torch.allclose(grad_dist, grad_param, rtol=1e-4, atol=1e-7)
    with pytest.raises(KeyError):
        npo.blend_anchor_stats({"log_probs": a_theta["log_probs"]}, a_slow, alpha)


def test_blend_anchor_stats_avoids_bf16_underflow():
    torch.manual_seed(7)
    alpha = 0.9
    x = torch.randn(16, 32, dtype=torch.bfloat16)
    w_m = torch.randn(32, VOCAB, dtype=torch.float32)
    w_theta = (w_m + 5e-3 * torch.randn_like(w_m)).to(torch.bfloat16)
    w_m_bf16 = w_m.to(torch.bfloat16)
    w_phi_bf16 = (alpha * w_theta.float() + (1.0 - alpha) * w_m_bf16.float()).to(torch.bfloat16)
    w_phi_fp64 = alpha * w_theta.double() + (1.0 - alpha) * w_m_bf16.double()

    ids, log_mu = _sampler_head(torch.randn(16, VOCAB, dtype=torch.float32))
    sampled = torch.randint(0, VOCAB, (16,))

    a_ref = npo.partition_statistics(x.double() @ w_phi_fp64, ids, log_mu, sampled)
    s_ref = npo.partition_statistics(
        x.double() @ w_theta.double(), ids, log_mu, sampled,
        anchor_head_log_probs=a_ref["head_log_probs"],
        anchor_tail_log_prob=a_ref["tail_log_prob"],
    )
    a_param = npo.partition_statistics(x @ w_phi_bf16, ids, log_mu, sampled)
    s_param = npo.partition_statistics(
        x @ w_theta, ids, log_mu, sampled,
        anchor_head_log_probs=a_param["head_log_probs"],
        anchor_tail_log_prob=a_param["tail_log_prob"],
    )
    a_dist = npo.blend_anchor_stats(
        npo.partition_statistics(x @ w_theta, ids, log_mu, sampled),
        npo.partition_statistics(x @ w_m_bf16, ids, log_mu, sampled),
        alpha,
    )
    s_dist = npo.partition_statistics(
        x @ w_theta, ids, log_mu, sampled,
        anchor_head_log_probs=a_dist["head_log_probs"],
        anchor_tail_log_prob=a_dist["tail_log_prob"],
    )
    err_param = (s_param["var"].mean() - s_ref["var"].mean()).abs()
    err_dist = (s_dist["var"].mean() - s_ref["var"].mean()).abs()
    assert err_dist < err_param * 0.25


def test_anchor_forward_dist_mode_and_validation():
    torch.manual_seed(11)
    B, T, A = 2, 7, 4
    emb = torch.nn.Embedding(VOCAB, 8)
    head = torch.nn.Linear(8, VOCAB, bias=False)

    class ToyActor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = emb
            self.head = head

        def forward(self, sequences, action_mask=None, attention_mask=None, return_output=False, **kwargs):
            return {"logits": self.head(self.emb(sequences))}

    actor = ToyActor()
    slow = npo.init_slow_average(actor)
    with torch.no_grad():
        actor.head.weight.add_(0.05 * torch.randn_like(actor.head.weight))
    sequences = torch.randint(0, VOCAB, (B, T))
    action_mask = torch.ones(B, A, dtype=torch.bool)
    attention_mask = torch.ones(B, T, dtype=torch.long)
    top_ids = torch.randint(0, VOCAB, (B, K, A))
    top_lp = torch.full((B, K, A), -math.log(VOCAB), dtype=torch.float32)

    out_param = npo.anchor_forward(
        actor, slow, 0.9, sequences, action_mask, attention_mask, top_ids, top_lp, anchor_mode="param"
    )
    out_dist = npo.anchor_forward(
        actor, slow, 0.9, sequences, action_mask, attention_mask, top_ids, top_lp, anchor_mode="dist"
    )
    assert set(out_param.keys()) == set(out_dist.keys())
    assert torch.allclose(out_param["log_probs"], out_dist["log_probs"], atol=1e-2)
    with pytest.raises(ValueError, match="anchor_mode"):
        npo.anchor_forward(
            actor, slow, 0.9, sequences, action_mask, attention_mask, top_ids, top_lp, anchor_mode="bad"
        )
