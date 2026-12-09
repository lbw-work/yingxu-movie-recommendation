import unittest

import numpy as np
import pandas as pd

from .features import GENRE, WATCH_COLUMNS, item_statistics, make_features, user_statistics, watch_events


class FeaturesTest(unittest.TestCase):
    def setUp(self):
        self.catalog = pd.DataFrame(
            {"release_year": [2016, 2017, 2018], GENRE: ["Sci-Fi"] * 3},
            index=pd.Index([1, 2, 3], name="item_id"),
        )

    def test_training_statistics_exclude_current_date(self):
        events = watch_events(pd.DataFrame([
            (10, 1, "2021-03-13", 100),
            (10, 2, "2021-03-13", 20),
            (10, 3, "2021-03-14", 40),
            (20, 1, "2021-03-14", 20),
            (30, 1, "2021-03-14", 0),
        ], columns=WATCH_COLUMNS), self.catalog)
        features = make_features(events, self.catalog, item_statistics(events, before_day=True),
                                 user_statistics(events, before_day=True))
        self.assertEqual(features["has_history"].tolist(), [0, 0, 1, 0, 0])
        self.assertAlmostEqual(features["user_mean_ratio"].iloc[2], 0.6)
        self.assertAlmostEqual(features["genre_completion_rate"].iloc[2], 0.5)
        np.testing.assert_allclose(features["item_completion_rate"], [0.5, 0.5, 0.5, 11/21, 11/21])

    def test_frozen_features_handle_missing_history(self):
        train = watch_events(pd.DataFrame([(10, 1, "2021-03-13", 100)], columns=WATCH_COLUMNS), self.catalog)
        history = watch_events(pd.DataFrame([(20, 2, "2021-03-13", 50)], columns=WATCH_COLUMNS), self.catalog)
        targets = pd.DataFrame([(20, 1, pd.Timestamp("2021-03-14")), (30, 1, pd.Timestamp("2021-03-14"))],
                               columns=WATCH_COLUMNS[:3])
        features = make_features(targets, self.catalog, item_statistics(train), user_statistics(history))
        self.assertEqual(features["has_history"].tolist(), [1, 0])
        self.assertAlmostEqual(features["genre_mean_ratio"].iloc[0], 0.5)
        self.assertTrue(pd.isna(features["genre_mean_ratio"].iloc[1]))
        np.testing.assert_allclose(features["item_completion_rate"], [11/21, 11/21])


if __name__ == "__main__":
    unittest.main()
