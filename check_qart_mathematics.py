"""CPU-only numerical checks accompanying QART_MATHEMATICAL_FOUNDATION.md.

These are algebra/evidence checks, not proofs, training, or model evaluation.
No torch, Modal, GPU, network, or model-weight dependency is imported.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def kl(p, q):
    p, q = np.asarray(p), np.asarray(q)
    active = p > 0
    return float(np.sum(p[active] * (np.log(p[active]) - np.log(q[active]))))


def ce(p, q):
    return float(-np.sum(np.asarray(p) * np.log(q)))


def close(a, b, tolerance=1e-10):
    assert np.allclose(a, b, rtol=tolerance, atol=tolerance), (a, b)


def finite_gradient(function, point, step=1e-5):
    gradient = np.zeros_like(point, dtype=np.float64)
    for i in range(len(point)):
        plus, minus = point.copy(), point.copy()
        plus[i] += step
        minus[i] -= step
        gradient[i] = (function(plus) - function(minus)) / (2 * step)
    return gradient


def check_empirical_projection():
    # Two source batches with 2 and 3 active tokens, including repeated prefixes.
    batches = [[(0, 0), (1, 1)], [(0, 1), (0, 1), (2, 2)]]
    q = softmax([[0.4, 0.1, -0.3], [0.2, 0.8, -0.1], [-0.7, 0.3, 0.5]])
    rho = np.zeros_like(q)
    losses = []
    for batch in batches:
        losses.append(np.mean([-np.log(q[h, a]) for h, a in batch]))
        for h, a in batch:
            rho[h, a] += 1 / (len(batches) * len(batch))
    close(rho.sum(), 1)
    direct = float(np.mean(losses))
    projected = 0.0
    for h, mass in enumerate(rho.sum(axis=1)):
        nu = rho[h] / mass
        entropy = -sum(v * np.log(v) for v in nu if v > 0)
        projected += mass * (entropy + kl(nu, q[h]))
    close(direct, projected)
    global_token_mean = float(np.mean([-np.log(q[h, a]) for batch in batches for h, a in batch]))
    assert abs(direct - global_token_mean) > 1e-4
    # Equation (3b): EOS=0, horizon=2, observations 10 / 0 / 11.
    # The first source batch has 3 observed tokens; the second has 2.
    sequence_q = np.array([0.7 * 0.4, 0.3, 0.7 * 0.6])
    close(sequence_q.sum(), 1)
    record_weights = np.array([1 / 6, 1 / 6, 1 / 4])
    scale = float(record_weights.sum())
    omega = record_weights / scale
    token_objective = 0.5 * ((-np.log(sequence_q[0]) - np.log(sequence_q[1])) / 3
                             - np.log(sequence_q[2]) / 2)
    close(token_objective, scale * ce(omega, sequence_q))
    close(token_objective, scale * (ce(omega, omega) + kl(omega, sequence_q)))
    return {"batch_mean_nll": direct, "global_token_mean_nll": global_token_mean,
            "sequence_projection_scale_s": scale, "sequence_projection_nll": token_objective}


def check_positive_event_and_reward_bridge():
    b = np.array([0.10, 0.20, 0.30, 0.40])
    q = np.array([0.30, 0.10, 0.40, 0.20])
    accepted = np.array([True, False, True, False])
    nu = b * accepted / b[accepted].sum()
    conditional_q = q * accepted / q[accepted].sum()
    divergence = kl(nu, q)
    close(divergence, kl(nu, conditional_q) - np.log(q[accepted].sum()))
    assert q[accepted].sum() >= np.exp(-divergence) - 1e-12
    # Accepted verifier labels need not all be true positives.
    desired_reward = np.array([1.0, 0.0, 0.0, 0.0])
    xi = 1 - nu @ desired_reward
    lower = max(0.0, 1 - xi - np.sqrt(divergence / 2))
    assert q @ desired_reward >= lower - 1e-12
    logits = np.log(b)
    success = lambda z: float(softmax(z) @ accepted)
    objective = lambda z: ce(nu, softmax(z))
    close(finite_gradient(objective, logits),
          -finite_gradient(success, logits) / success(logits), tolerance=1e-8)
    return {"sequence_kl": divergence, "accepted_probability": float(q[accepted].sum()),
            "accepted_probability_lower_bound": float(np.exp(-divergence))}


def check_quantized_logit_identity():
    rng = np.random.default_rng(42)
    maximum_error = 0.0
    for _ in range(100):
        z, error = rng.normal(size=7), rng.normal(scale=0.3, size=7)
        target = rng.dirichlet(np.ones(7))
        p, q = softmax(z), softmax(z + error)
        lhs = ce(target, q) - ce(target, p)
        rhs = float((p - target) @ error) + kl(p, q)
        close(lhs, rhs)
        maximum_error = max(maximum_error, abs(lhs - rhs))
    ptq_loss = (round(0.49) + round(0.49) - 0.98) ** 2
    feasible_loss = (1 + 0 - 0.98) ** 2
    close(ptq_loss, 0.9604)
    close(feasible_loss, 0.0004)
    return {"max_identity_abs_error": maximum_error, "toy_ptq_squared_loss": ptq_loss,
            "toy_task_aware_squared_loss": feasible_loss}


def check_mixture_objective_gradient():
    teacher = np.array([0.6, 0.3, 0.1])
    target = np.array([1.0, 0.0, 0.0])
    logits = np.array([0.4, -0.1, 0.6])
    for coefficient in (0.0, 0.1, 1.0, 10.0):
        q = softmax(logits)
        mixture = (target + coefficient * teacher) / (1 + coefficient)
        teacher_entropy = ce(teacher, teacher)
        lhs = ce(target, q) + coefficient * kl(teacher, q)
        rhs = (1 + coefficient) * ce(mixture, q) - coefficient * teacher_entropy
        close(lhs, rhs)
        objective = lambda z: ce(target, softmax(z)) + coefficient * kl(teacher, softmax(z))
        expected_gradient = (q - target) + coefficient * (q - teacher)
        close(finite_gradient(objective, logits), expected_gradient, tolerance=1e-8)
        optimum_gradient = (mixture - target) + coefficient * (mixture - teacher)
        close(optimum_gradient, np.zeros(3))
    p = np.array([0.6, 0.4])
    moved = np.array([0.9, 0.1])
    assert -np.log(moved[0]) < -np.log(p[0]) and kl(p, moved) > 0
    return {"binary_kl_after_hard_target_improvement": kl(p, moved),
            "binary_lambda1_optimum": [0.8, 0.2]}


def check_runtime_nll_bound():
    qdq = softmax([[0.2, 0.4, -0.1], [-0.2, 0.3, 0.4]])
    native = softmax([[0.3, 0.2, -0.1], [-0.1, 0.4, 0.3]])
    rho = np.array([[0.05, 0.15, 0.1], [0.2, 0.25, 0.25]])
    gap = float(abs(-np.sum(rho * np.log(qdq)) + np.sum(rho * np.log(native))))
    delta = float(np.sum(rho * abs(np.log(qdq) - np.log(native))))
    assert gap <= delta + 1e-12
    return {"nll_difference": gap, "absolute_logprob_bound": delta}


def check_sequence_chain_rule():
    rng = np.random.default_rng(7)
    horizon = 4
    prefixes = [s for length in range(horizon) for s in itertools.product((0, 1), repeat=length)]
    p = {s: softmax(rng.normal(size=2)) for s in prefixes}
    q = {s: softmax(rng.normal(size=2)) for s in prefixes}
    sequence_p, sequence_q, chain_kl = [], [], 0.0
    occupancy = {}
    for prefix in prefixes:
        mass = 1.0
        for i, action in enumerate(prefix):
            mass *= p[prefix[:i]][action]
        occupancy[prefix] = mass / horizon
        chain_kl += mass * kl(p[prefix], q[prefix])
    for sequence in itertools.product((0, 1), repeat=horizon):
        sequence_p.append(np.prod([p[sequence[:i]][a] for i, a in enumerate(sequence)]))
        sequence_q.append(np.prod([q[sequence[:i]][a] for i, a in enumerate(sequence)]))
    sequence_p, sequence_q = np.array(sequence_p), np.array(sequence_q)
    close(sequence_p.sum(), 1)
    close(sequence_q.sum(), 1)
    close(sum(occupancy.values()), 1)
    close(kl(sequence_p, sequence_q), chain_kl)
    # A full-support comparison measure makes the coverage hypothesis explicit.
    replay_mass = 1 / len(prefixes)
    coverage = max(occupancy.values()) / replay_mass
    epsilon = replay_mass * sum(kl(p[s], q[s]) for s in prefixes)
    assert chain_kl <= horizon * coverage * epsilon + 1e-12
    tv = float(abs(sequence_p - sequence_q).sum() / 2)
    assert tv <= np.sqrt(chain_kl / 2) + 1e-12
    reward = np.array([sum(s) >= 3 for s in itertools.product((0, 1), repeat=horizon)])
    assert abs((sequence_p - sequence_q) @ reward) <= tv + 1e-12
    return {"horizon": horizon, "chain_rule_kl": chain_kl, "sequence_tv": tv,
            "finite_toy_coverage_C": float(coverage), "token_kl_epsilon": float(epsilon)}


def check_order_counterexample():
    a, b, eta = 0.0, 1.0, 0.5
    output = {}
    for initial in (0.0, 1.0):
        update = lambda w, target: w - eta * (w - target)
        ab = update(update(initial, a), b)
        ba = update(update(initial, b), a)
        close(ab - ba, eta ** 2 * (b - a))
        output[str(initial)] = {"AB": ab, "BA": ba}
    close(output['0.0']['AB'], 0.5)
    close(output['1.0']['BA'], 0.5)
    return output


def check_saved_evidence(root):
    folder = root / 'local_runs/qart-avg4-s42-20261205-a01'
    report_path, audit_path = folder / 'report.json', folder / 'independent_audit.json'
    report, audit = [json.loads(p.read_text(encoding='utf-8')) for p in (report_path, audit_path)]
    assert report['status'] == 'COMPLETE' and audit['status'] == 'PASS'
    assert report['new_optimizer_steps'] == audit['new_optimizer_steps'] == 0
    expected = {'c0_bf16': (602, 869), 'c0_ptq': (514, 710),
                'rl_bf16': (645, 958), 'rl_ptq': (531, 765),
                'matched_sft_bf16': (634, 923), 'matched_sft_ptq': (565, 811),
                'qat_bf16_off': (651, 968), 'qat_nvfp4': (570, 867),
                'recovery_bf16': (671, 1003), 'recovery_nvfp4': (582, 868),
                'kl_bf16_off': (667, 996), 'kl_nvfp4': (617, 899)}
    for name, counts in expected.items():
        actual = report['variants'][name]
        assert tuple(actual[split]['correct'] for split in ('dev', 'math500')) == counts
        assert tuple(actual[split]['samples'] for split in ('dev', 'math500')) == (1024, 2000)
    score = lambda name: report['variants'][name]['math500']['avg_at_4']
    results = {}
    for label, ab, an, bb, bn, contrast in (
        ('qat_minus_matched_sft', 'qat_bf16_off', 'qat_nvfp4', 'matched_sft_bf16', 'matched_sft_ptq',
         'qat_vs_matched_sft_quant_gap_math500'),
        ('kl_minus_qat', 'kl_bf16_off', 'kl_nvfp4', 'qat_bf16_off', 'qat_nvfp4',
         'kl_vs_qat_quant_gap_math500'),
    ):
        native_gain = score(an) - score(bn)
        shadow_gain = score(ab) - score(bb)
        gap_reduction = (score(bb) - score(bn)) - (score(ab) - score(an))
        close(native_gain, shadow_gain + gap_reduction)
        close(gap_reduction, audit['contrasts'][contrast]['difference_in_quant_gaps'])
        results[label] = {"native_gain_pp": native_gain * 100,
                          "bf16_shadow_gain_pp": shadow_gain * 100,
                          "quant_gap_reduction_pp": gap_reduction * 100,
                          "gap_reduction_bootstrap95_pp":
                              [v * 100 for v in audit['contrasts'][contrast]['bootstrap95']]}
    results['source_sha256'] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (report_path, audit_path)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    checks = {}
    for check in (check_empirical_projection, check_positive_event_and_reward_bridge,
                  check_quantized_logit_identity, check_mixture_objective_gradient,
                  check_runtime_nll_bound, check_sequence_chain_rule, check_order_counterexample):
        checks[check.__name__] = {"status": "PASS", "details": check()}
    checks['check_saved_evidence'] = {"status": "PASS", "details": check_saved_evidence(root)}
    result = {"status": "PASS", "kind": "CPU_ALGEBRA_AND_EXISTING_EVIDENCE_ONLY",
              "checks": checks, "gpu_jobs_launched": 0, "new_ml_experiments": 0,
              "note": "Numerical sanity checks do not replace analytical proofs or establish generalization."}
    text = json.dumps(result, indent=2, ensure_ascii=False) + '\n'
    if args.output:
        output = args.output if args.output.is_absolute() else root / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding='utf-8')
    print(json.dumps({"status": result['status'], "checks_passed": len(checks),
                      "gpu_jobs_launched": 0, "output": str(args.output) if args.output else None}))


if __name__ == '__main__':
    main()
