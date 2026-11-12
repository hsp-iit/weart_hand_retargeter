"""Offline checks for the force-transient detector; no hardware connection."""

import math
import unittest

from weart_combined_controller.impact_detection import ForceImpactDetector


class ForceImpactDetectorTest(unittest.TestCase):
    def setUp(self):
        self.detector = ForceImpactDetector(
            min_delta=0.5, min_rate=20.0, cooldown_s=0.25, max_gap_s=0.5
        )

    def test_initial_contact_is_not_an_impact(self):
        self.assertIsNone(self.detector.update((0.0, 0.0, 20.0), 1.0))
        self.assertIsNone(self.detector.update((0.0, 0.0, 20.0), 1.05))

    def test_noise_and_slow_loading_are_ignored(self):
        for index in range(20):
            self.assertIsNone(
                self.detector.update((0.0, 0.0, 3.0 + 0.1 * index), 1.0 + 0.05 * index)
            )
        self.assertIsNone(self.detector.update((0.0, 0.0, 5.6), 2.0))

    def test_direction_change_at_constant_magnitude_is_detected(self):
        self.detector.update((0.0, 0.0, 3.0), 1.0)
        impact = self.detector.update((1.8, 0.0, 2.4), 1.05)
        self.assertIsNotNone(impact)
        self.assertAlmostEqual(impact[0], math.sqrt(3.6))

    def test_impact_above_haptic_full_scale_is_detected(self):
        self.detector.update((0.0, 0.0, 30.0), 1.0)
        self.assertIsNotNone(self.detector.update((0.0, 0.0, 34.0), 1.05))

    def test_rebound_is_suppressed_and_later_impact_is_allowed(self):
        self.detector.update((0.0, 0.0, 3.0), 1.0)
        self.assertIsNotNone(self.detector.update((0.0, 0.0, 5.0), 1.05))
        self.assertIsNone(self.detector.update((0.0, 0.0, 3.0), 1.10))
        for now in (1.15, 1.20, 1.25, 1.30):
            self.assertIsNone(self.detector.update((0.0, 0.0, 3.0), now))
        self.assertIsNotNone(self.detector.update((0.0, 0.0, 5.0), 1.35))

    def test_release_gap_and_nonpositive_time_are_ignored(self):
        self.detector.update((0.0, 0.0, 3.0), 1.0)
        self.assertIsNone(self.detector.update((0.0, 0.0, 0.0), 1.05))
        self.assertIsNone(self.detector.update((0.0, 0.0, 20.0), 2.0))
        self.assertIsNone(self.detector.update((0.0, 0.0, 24.0), 2.0))
        self.assertIsNone(self.detector.update((0.0, 0.0, 28.0), 1.9))

    def test_invalid_sample_resets_history(self):
        self.detector.update((0.0, 0.0, 3.0), 1.0)
        self.assertIsNone(self.detector.update((math.nan, 0.0, 5.0), 1.05))
        self.assertIsNone(self.detector.update((0.0, 0.0, 10.0), 1.10))


if __name__ == "__main__":
    unittest.main()
