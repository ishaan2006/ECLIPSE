from compiler.estimate_kernel_cycles import (
    K1_BEST_COMMITTED_TICKS,
    K1_PASS_MACS,
    K1_SEED_TICKS,
    estimate_stage3_architecture_ticks_32k_per_token,
    estimate_stage3_ticks_32k_per_token_rebased,
)


def test_k1_pass_has_the_documented_mac_count():
    assert K1_PASS_MACS == 360_448


def test_rebased_estimate_is_below_the_old_one_and_sums_its_parts():
    old = estimate_stage3_architecture_ticks_32k_per_token()
    new = estimate_stage3_ticks_32k_per_token_rebased()
    assert 107_000 < old < 107_100
    assert abs(new["total"] - (new["matrix_multiplies"] + new["top32"] + new["divisions"] + new["other_overhead"])) < 1e-6
    assert new["total"] < old / 2


def test_rebased_cost_per_mac_follows_k1_speedup():
    seed = estimate_stage3_ticks_32k_per_token_rebased(k1_ticks=K1_SEED_TICKS)["ticks_per_mac"]
    best = estimate_stage3_ticks_32k_per_token_rebased(k1_ticks=K1_BEST_COMMITTED_TICKS)["ticks_per_mac"]
    assert round(seed / best, 3) == round(K1_SEED_TICKS / K1_BEST_COMMITTED_TICKS, 3)
