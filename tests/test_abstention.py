import unittest

from sovereign_bench.abstention import (
    VerdictCounts, trials_needed_for_bound, wilson_upper)


class TestAbstention(unittest.TestCase):
    def test_zero_failures_bounds_not_proves(self):
        # 0/35 false flags: upper bound ~9.9%, not 0%.
        self.assertAlmostEqual(wilson_upper(0, 35), 0.099, places=2)
        self.assertGreater(wilson_upper(0, 35), 0.05)

    def test_rule_of_three(self):
        self.assertEqual(trials_needed_for_bound(0.01), 300)
        self.assertEqual(trials_needed_for_bound(0.05), 60)

    def test_abstention_never_counts_as_success(self):
        c = VerdictCounts(mutant_flagged=29, mutant_abstained=1,
                          control_accepted=32, control_abstained=3)
        self.assertAlmostEqual(c.sensitivity, 29 / 30)
        self.assertAlmostEqual(c.strict_specificity, 32 / 35)
        self.assertAlmostEqual(c.balanced_accuracy, 0.940, places=3)
        self.assertAlmostEqual(c.abstention_rate, 4 / 65)

    def test_gate_fails_honestly(self):
        # Grand-banc-like partial: 4/328 false discordant cannot meet 1.5%.
        c = VerdictCounts(mutant_flagged=305, mutant_missed=8,
                          mutant_abstained=9, control_accepted=285,
                          control_flagged=4, control_abstained=39)
        self.assertGreater(c.false_discordant_upper, 0.015)
        self.assertFalse(c.meets(max_false_discordant_upper=0.015,
                                 max_abstention=0.20))


if __name__ == "__main__":
    unittest.main()
