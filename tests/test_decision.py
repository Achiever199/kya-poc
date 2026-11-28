import os, random, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kya.decision import ACTIONS, choose_action, expected_costs


class DecisionTests(unittest.TestCase):
    def test_matrix_values(self):
        c = expected_costs(0.0, 1000); self.assertEqual([c[a] for a in ACTIONS], [0, 20, 150, 500])
        c = expected_costs(1.0, 1000); self.assertEqual([c[a] for a in ACTIONS], [1000, 300, 100, 0])

    def test_extremes(self):
        self.assertEqual(choose_action(0.0, 5000, False)[0], "allow")
        self.assertEqual(choose_action(1.0, 5000, False)[0], "block")

    def test_amount_changes_action_at_same_probability(self):
        small = choose_action(0.1, 100, False)[0]
        large = choose_action(0.1, 50000, False)[0]
        self.assertEqual(small, "allow")
        self.assertNotEqual(large, "allow")

    def test_policy_floor_never_allows(self):
        """No (p, amount) can yield 'allow' when no_auto_approve is set (grid + random)."""
        rng = random.Random(0)
        pairs = [(p / 100, a) for p in range(101) for a in (0, 1, 50, 500, 5000, 1e6)]
        pairs += [(rng.random(), rng.uniform(0, 1e7)) for _ in range(20000)]
        for p, a in pairs:
            self.assertNotEqual(choose_action(p, a, True)[0], "allow")

    def test_nan_probability_still_never_allows_under_floor(self):
        self.assertNotEqual(choose_action(float("nan"), 100.0, True)[0], "allow")

    def test_out_of_range_inputs_are_clamped(self):
        self.assertNotEqual(choose_action(5.0, 100, True)[0], "allow")
        self.assertNotEqual(choose_action(-3.0, -100, True)[0], "allow")


if __name__ == "__main__":
    unittest.main()
