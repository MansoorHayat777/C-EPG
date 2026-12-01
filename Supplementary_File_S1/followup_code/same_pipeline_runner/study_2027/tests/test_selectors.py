import itertools
import unittest

import numpy as np

from study_2027.selectors import select_pseudolabels


class SelectorTests(unittest.TestCase):
    def run_selector(self, rows, name, budgets=None, **config):
        rows = np.asarray(rows, dtype=float).reshape(-1, 3)
        return select_pseudolabels(rows[:, 0].astype(int), rows[:, 1].astype(int),
                                   rows[:, 2], np.ones(len(rows), dtype=bool),
                                   budgets or {1: 1, 2: 1}, name, config=config)

    def test_empty_and_zero_budget(self):
        out = self.run_selector([], 'pre_admission_competitive', {1: 0})
        self.assertEqual(len(out['selected_ids']), 0)
        out = self.run_selector([(1, 1, .2)], 'post_admission_min_score', {1: 0})
        self.assertEqual(len(out['selected_ids']), 0)

    def test_post_admission_only_admitted_classes(self):
        rows = [(7, 1, .1), (7, 2, .01), (8, 2, .001)]
        post = self.run_selector(rows, 'post_admission_min_score')
        pre = self.run_selector(rows, 'pre_admission_competitive')
        self.assertEqual(dict(zip(post['selected_ids'], post['selected_labels'])), {7: 1, 8: 2})
        self.assertEqual(dict(zip(pre['selected_ids'], pre['selected_labels'])), {8: 2})
        # Class 2 owns 7 before admission, though it admits lower-cost 8.
        rows = [(7, 1, .1), (7, 2, .01), (8, 2, .001), (9, 1, .2)]
        post = self.run_selector(rows, 'post_admission_min_score')
        pre = self.run_selector(rows, 'pre_admission_competitive')
        self.assertEqual(post['selected_ids'].tolist(), [7, 8])
        self.assertEqual(pre['selected_ids'].tolist(), [8, 9])

    def test_exact_ties_and_all_class_orders(self):
        rows = [(1, 1, .2), (1, 2, .2), (1, 3, .2),
                (2, 1, .4), (3, 2, .3), (4, 3, .1)]
        for name in ('pre_admission_competitive', 'post_admission_min_score',
                     'quota_preserving_competitive'):
            expected = None
            for order in itertools.permutations((1, 2, 3)):
                permuted = [p for c in order for p in rows if p[1] == c]
                out = self.run_selector(permuted, name, {1: 1, 2: 1, 3: 1})
                current = (out['selected_ids'].tolist(), out['selected_labels'].tolist())
                if expected is None:
                    expected = current
                self.assertEqual(expected, current)

    def test_duplicate_pair_keeps_lowest_score(self):
        out = self.run_selector([(1, 1, .5), (1, 1, .2), (2, 2, .1)],
                                'post_admission_min_score')
        self.assertEqual(out['selected_scores'].tolist(), [.2, .1])

    def test_count_matched_without_labels(self):
        rows = [(1, 1, .1), (2, 1, .2), (3, 2, .3)]
        out = self.run_selector(rows, 'count_matched_score', {1: 2, 2: 1}, target_count=2)
        self.assertEqual(out['selected_ids'].tolist(), [1, 2])
        for seed in (3, 3):
            random = select_pseudolabels(
                [1, 2, 3], [1, 1, 2], [.1, .2, .3], [True] * 3,
                {1: 2, 2: 1}, 'random_removal', seed=seed, config={'target_count': 2})
            self.assertEqual(len(random['selected_ids']), 2)

    def test_fixed_ids_isolates_label_changes(self):
        rows = [(1, 1, .2), (1, 2, .1), (2, 1, .05), (3, 2, .03)]
        normal = self.run_selector(rows, 'independent', {1: 2, 2: 2})
        fixed = self.run_selector(rows, 'fixed_ids_independent_labels',
                                  {1: 2, 2: 2}, target_ids=[1, 3])
        self.assertEqual(fixed['selected_ids'].tolist(), [1, 3])
        self.assertEqual(fixed['selected_labels'].tolist(), [2, 2])
        self.assertTrue(set(fixed['selected_ids']).issubset(set(normal['selected_ids'])))

    def test_class_matched_filter_exact_composition(self):
        rows = [(1, 1, .1), (2, 1, .2), (3, 1, .3),
                (4, 2, .1), (5, 2, .2)]
        out = self.run_selector(rows, 'class_count_matched_independent',
                                {1: 3, 2: 2}, target_class_counts={1: 2, 2: 1})
        self.assertEqual(out['selected_ids'].tolist(), [1, 2, 4])
        self.assertEqual(out['class_counts'], {1: 2, 2: 1})


if __name__ == '__main__':
    unittest.main()
