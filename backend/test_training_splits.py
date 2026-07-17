"""Regression tests for actor-disjoint stratified cross-validation."""

import unittest

import numpy as np

from train import _calibrate_temperature, actor_disjoint_folds


class ActorDisjointFoldTests(unittest.TestCase):
    def test_every_actor_is_wholly_inside_one_side_of_each_fold(self) -> None:
        groups = np.repeat(np.arange(1, 11), 4)
        labels = np.tile(np.arange(4), 10)
        splits = actor_disjoint_folds(labels, groups, folds=5)

        self.assertEqual(len(splits), 5)
        validation_actors: set[int] = set()
        for train_indices, validation_indices in splits:
            train_actors = set(groups[train_indices])
            fold_actors = set(groups[validation_indices])
            self.assertFalse(train_actors & fold_actors)
            validation_actors.update(fold_actors)
            self.assertEqual(set(labels[validation_indices]), {0, 1, 2, 3})
        self.assertEqual(validation_actors, set(range(1, 11)))

    def test_temperature_is_fitted_only_from_supplied_logits(self) -> None:
        logits = np.array([[8.0, 0.0], [0.0, 8.0], [8.0, 0.0]], dtype=np.float32)
        labels = np.array([0, 1, 1])
        self.assertGreater(_calibrate_temperature(logits, labels), 1.0)


if __name__ == "__main__":
    unittest.main()
