from reclist.metrics.standard_metrics import coverage_at_k


def test_coverage_at_k_uses_each_rankings_prefix():
    products = dict.fromkeys(range(1, 8))
    predictions = [[1, 2, 3], [2, 4, 3], [5, 6, 7]]

    # The first two slots across all rankings contain 1, 2, 4, 5 and 6.
    assert coverage_at_k(predictions, products, k=2) == 5 / 7
    assert coverage_at_k(predictions[::-1], products, k=2) == 5 / 7
