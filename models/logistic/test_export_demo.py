import json
import unittest
from unittest.mock import patch

from .export_demo import embed_results, export_predictions, read_dataset


class ExportDemoTest(unittest.TestCase):
    def test_embedding_is_repeatable_and_keeps_dataset(self):
        html = '<script type="application/json" id="dataset">{"movies":[]}</script><script>run()</script>'
        first = embed_results(html, {"version": 1})
        second = embed_results(first, {"version": 2})
        self.assertEqual(second.count('id="model-results"'), 1)
        self.assertIn('{"version":2}', second)
        self.assertEqual(read_dataset(second), {"movies": []})
        self.assertEqual(embed_results(second, {"version": 2}), second)

    def test_embedded_text_cannot_close_script(self):
        result = {"text": "</script><script>unsafe()</script>"}
        html = embed_results("<script>run()</script>", result)
        self.assertEqual(html.count("</script>"), 2)
        payload = html.split(">", 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(payload), result)

    def test_export_excludes_same_day_and_future_history(self):
        bundle = {"metadata": {"input_rows": {"train": 10}}, "catalog": {1: {}, 2: {}}}
        dataset = {"movies": [{"id": 1}, {"id": 2}], "profileHistory": [
            {"id": 1, "day": "2021-08-06", "pct": 90},
            {"id": 2, "day": "2021-08-07", "pct": 100},
            {"id": 2, "day": "2021-08-08", "pct": 100},
        ]}
        metrics = {"selected_variant": "with_history", "test": {
            "with_history": {"overall": {"log_loss": .6}}, "historical_rate": {"overall": {}},
        }}
        with patch("models.logistic.export_demo.rank_movies", return_value={
            "items": [{"item_id": 1, "completion_probability": .4},
                      {"item_id": 2, "completion_probability": .6}],
        }) as rank:
            result = export_predictions(bundle, dataset, "2021-08-07", metrics, metrics)
        self.assertEqual(result["history_count"], 1)
        self.assertEqual(result["evaluation"]["original"], {"log_loss": .6})
        self.assertNotIn("constant_validation_rate", result["evaluation"])
        self.assertEqual(rank.call_args_list[0].kwargs["history"], [])
        self.assertEqual(rank.call_args_list[1].kwargs["history"], [
            {"item_id": 1, "last_watch_dt": "2021-08-06", "watched_pct": 90},
        ])

    def test_calibrated_export_keeps_comparable_baselines(self):
        bundle = {"metadata": {"input_rows": {"train": 10}}, "catalog": {1: {}}}
        dataset = {"movies": [{"id": 1}], "profileHistory": []}
        baseline = {"selected_variant": "with_history", "test": {
            "with_history": {"overall": {"log_loss": .6}},
            "historical_rate": {"overall": {"log_loss": .7}},
        }}
        metrics = {"selected_variant": "with_history", "test": {
            "with_history": {"overall": {"log_loss": .57}},
            "uncalibrated": {"overall": {"log_loss": .6, "accuracy": .65, "brier": .2}},
            "constant_validation_rate": {"overall": {"log_loss": .61, "roc_auc": .5}},
        }}
        with patch("models.logistic.export_demo.rank_movies", return_value={
            "items": [{"item_id": 1, "completion_probability": .4}],
        }):
            result = export_predictions(bundle, dataset, "2021-08-07", metrics, baseline)
        self.assertEqual(result["evaluation"], {
            "original": metrics["test"]["uncalibrated"]["overall"],
            "selected": metrics["test"]["with_history"]["overall"],
            "historical_rate": baseline["test"]["historical_rate"]["overall"],
            "constant_validation_rate": metrics["test"]["constant_validation_rate"]["overall"],
        })

    def test_calibrated_export_needs_no_separate_baseline(self):
        bundle = {"metadata": {"input_rows": {"train": 10}}, "catalog": {1: {}}}
        dataset = {"movies": [{"id": 1}], "profileHistory": []}
        metrics = {"selected_variant": "with_history", "test": {
            "with_history": {"overall": {"log_loss": .57}},
            "uncalibrated": {"overall": {"log_loss": .6, "accuracy": .65}},
            "historical_rate": {"overall": {"log_loss": .7}},
        }}
        with patch("models.logistic.export_demo.rank_movies", return_value={
            "items": [{"item_id": 1, "completion_probability": .4}],
        }):
            result = export_predictions(bundle, dataset, "2021-08-07", metrics)
        self.assertEqual(result["evaluation"], {
            "original": metrics["test"]["uncalibrated"]["overall"],
            "selected": metrics["test"]["with_history"]["overall"],
            "historical_rate": metrics["test"]["historical_rate"]["overall"],
        })


if __name__ == "__main__":
    unittest.main()
