import unittest

import numpy as np

from epg_module import epg_sample_selection


class CandidateMaskTests(unittest.TestCase):
    def test_label_blind_mask_can_admit_unlabeled_pixel_and_excludes_test(self):
        hsi = np.ones((2, 2, 2), dtype=np.float32)
        lidar = np.zeros((2, 2, 1), dtype=np.float32)
        gt = np.array([[1, 0], [1, 0]])
        gold = np.array([[True, False], [False, False]])
        test = np.array([[False, False], [True, False]])
        pool, preparation = epg_sample_selection(
            hsi, lidar, gt, {'class_1': [[0, 0]]}, gold, test,
            T_sam=1.0, T_h=1.0, topk_per_class=1,
            valid_mask_override=np.ones((2, 2), dtype=bool),
            selection_mask_path=None, selection_labels_path=None)
        epg_coords = pool['coords'][pool['status'] == 'epg'].tolist()
        self.assertIn([0, 1], epg_coords)
        self.assertNotIn([1, 0], epg_coords)
        self.assertFalse(preparation[1, 0])


if __name__ == '__main__':
    unittest.main()
