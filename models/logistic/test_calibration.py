import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .calibrate import fit_calibrator
from .predict import predict_probabilities


class CalibrationTest(unittest.TestCase):
    def test_optional_calibration_preserves_legacy_scores_and_ranking(self):
        features = pd.DataFrame({"x": [-2., -1., 0., 1., 2., 3.]})
        pipeline = LogisticRegression().fit(features, [0, 0, 0, 1, 1, 1])
        bundle = {"pipeline": pipeline, "metadata": {"features": ["x"]}}
        raw = pipeline.predict_proba(features)[:, 1]
        np.testing.assert_array_equal(predict_probabilities(bundle, features), raw)
        # A lower completion rate in the later window should lower the reported probabilities.
        bundle["calibrator"] = fit_calibrator(raw, pd.Series([0, 0, 0, 0, 0, 1]))
        calibrated = predict_probabilities(bundle, features)
        self.assertLess(calibrated.mean(), raw.mean())
        self.assertTrue(np.all((calibrated > 0) & (calibrated < 1)))
        np.testing.assert_array_equal(np.argsort(calibrated), np.argsort(raw))

    def test_reversed_validation_signal_is_not_silently_shipped(self):
        with self.assertRaisesRegex(ValueError, "preserve the original ranking"):
            fit_calibrator(np.array([0.1, 0.2, 0.8, 0.9]), pd.Series([1, 1, 0, 0]))


if __name__ == "__main__":
    unittest.main()
