import os
import sys
import torch

# Ensure project root is on sys.path for local imports
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from llm_trainer.core.loss import DPOLoss


def assert_close(a, b, eps=1e-6):
    assert abs(a - b) <= eps, f"Expected {a} ~ {b} within {eps}"


def test_standard_dpo_monotonic():
    # beta=1, label_smoothing=0
    loss_fn = DPOLoss(beta=1.0, label_smoothing=0.0)

    def make_loss(z):
        # Construct logps such that (pi_chosen - pi_reject) - (ref_chosen - ref_reject) = z
        batch = 8
        policy_chosen = torch.full((batch,), z / 2.0)
        policy_reject = torch.full((batch,), -z / 2.0)
        ref_chosen = torch.zeros(batch)
        ref_reject = torch.zeros(batch)
        return loss_fn(policy_chosen, policy_reject, ref_chosen, ref_reject).item()

    l_neg = make_loss(-1.0)
    l_zero = make_loss(0.0)
    l_pos = make_loss(1.0)

    assert l_neg > l_zero > l_pos, f"DPO loss not monotonic: {l_neg} !> {l_zero} !> {l_pos}"


def test_ipo_center():
    beta = 1.0
    loss_fn = DPOLoss(beta=beta, label_smoothing=0.0, loss_mode="ipo")

    def make_loss(z):
        batch = 8
        policy_chosen = torch.full((batch,), z / 2.0)
        policy_reject = torch.full((batch,), -z / 2.0)
        ref_chosen = torch.zeros(batch)
        ref_reject = torch.zeros(batch)
        return loss_fn(policy_chosen, policy_reject, ref_chosen, ref_reject).item()

    center = 1.0 / (2.0 * beta)
    l_center = make_loss(center)
    l_left = make_loss(center - 0.5)
    l_right = make_loss(center + 0.5)
    assert l_center < l_left and l_center < l_right, f"IPO squared loss not centered: {l_center} !< {l_left}, {l_right}"


def test_cdpo_regularization_increases_loss():
    beta = 1.0
    base_fn = DPOLoss(beta=beta, label_smoothing=0.0, cdpo_alpha=0.0)
    cdpo_fn = DPOLoss(beta=beta, label_smoothing=0.0, cdpo_alpha=0.5)

    batch = 8
    policy_chosen = torch.ones(batch) * 0.2
    policy_reject = torch.zeros(batch)
    ref_chosen = torch.zeros(batch)
    ref_reject = torch.zeros(batch)

    base = base_fn(policy_chosen, policy_reject, ref_chosen, ref_reject).item()
    cdpo = cdpo_fn(policy_chosen, policy_reject, ref_chosen, ref_reject).item()
    assert cdpo > base, f"cDPO regularization should increase loss when policy deviates: {cdpo} !> {base}"


def test_rdpo_behaviour():
    beta = 1.0
    delta = 0.5
    base_fn = DPOLoss(beta=beta, label_smoothing=0.0, rdpo_delta=0.0)
    rdpo_fn = DPOLoss(beta=beta, label_smoothing=0.0, rdpo_delta=delta)

    batch = 8

    # Negative margin -> additional penalty
    z_neg = -2.0
    policy_chosen = torch.full((batch,), z_neg / 2.0)
    policy_reject = torch.full((batch,), -z_neg / 2.0)
    ref_chosen = torch.zeros(batch)
    ref_reject = torch.zeros(batch)
    base_neg = base_fn(policy_chosen, policy_reject, ref_chosen, ref_reject).item()
    rdpo_neg = rdpo_fn(policy_chosen, policy_reject, ref_chosen, ref_reject).item()
    assert rdpo_neg > base_neg, f"RDPO should add penalty for negative margins: {rdpo_neg} !> {base_neg}"

    # Positive margin -> near zero penalty
    z_pos = 2.0
    policy_chosen = torch.full((batch,), z_pos / 2.0)
    policy_reject = torch.full((batch,), -z_pos / 2.0)
    base_pos = base_fn(policy_chosen, policy_reject, ref_chosen, ref_reject).item()
    rdpo_pos = rdpo_fn(policy_chosen, policy_reject, ref_chosen, ref_reject).item()
    assert abs(rdpo_pos - base_pos) < 1e-6, f"RDPO penalty should vanish for positive margins: {rdpo_pos} vs {base_pos}"


def test_apo_down_behaviour():
    beta = 1.0
    apo_fn = DPOLoss(beta=beta, label_smoothing=0.0, loss_mode="apo_down", rdpo_delta=0.0)

    batch = 4
    # Case A: higher chosen_logratio (policy chosen >> ref chosen)
    policy_chosen_A = torch.full((batch,), 2.0)
    ref_chosen_A = torch.full((batch,), 1.0)
    # Keep rejected fixed
    policy_reject = torch.full((batch,), 1.5)
    ref_reject = torch.full((batch,), 1.0)

    loss_A = apo_fn(policy_chosen_A, policy_reject, ref_chosen_A, ref_reject).item()

    # Case B: lower chosen_logratio (policy chosen << ref chosen)
    policy_chosen_B = torch.full((batch,), 0.0)
    ref_chosen_B = torch.full((batch,), 1.0)
    loss_B = apo_fn(policy_chosen_B, policy_reject, ref_chosen_B, ref_reject).item()

    # Minimizing APO-down should favor lower chosen_logratio (push down chosen probs)
    assert loss_B < loss_A, f"APO-down loss should decrease when chosen_logratio decreases: {loss_B} !< {loss_A}"


if __name__ == "__main__":
    test_standard_dpo_monotonic()
    test_ipo_center()
    test_cdpo_regularization_increases_loss()
    test_rdpo_behaviour()
    test_apo_down_behaviour()
    print("All DPOLoss tests passed.")