"""Does the promise hold? Simulate it many times and count how often it is broken."""
import random

from quotecheck.threshold import chance_of_so_few, find_line, highest_plausible_rate, interval


def test_known_values():
    assert abs(chance_of_so_few(0, 59, 0.05) - 0.95 ** 59) < 1e-9
    assert chance_of_so_few(0, 58, 0.05) > 0.05 >= chance_of_so_few(0, 59, 0.05)  # the auditor's "59 with no errors"
    assert abs(highest_plausible_rate(0, 59) - 0.0495) < 0.0005
    low, high = interval(90, 100)
    assert abs(low - 0.8238) < 0.0005 and abs(high - 0.9510) < 0.0005


def test_too_small_a_sample_gets_no_promise():
    assert find_line([0.1] * 50, limit=0.05) is None
    assert find_line([0.1] * 60, limit=0.05) is not None


def test_the_promise_is_kept():
    """Scores of false claims are uniform here, so the true slip rate at line t is exactly 1 - t."""
    rng, broken, tries = random.Random(0), 0, 2000
    for _ in range(tries):
        line = find_line([rng.random() for _ in range(300)], limit=0.05)
        broken += (1 - line) > 0.05
    assert broken / tries < 0.06  # allowed 5%, plus a little for simulation noise
