from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.prepare_data import prepare_dataset
from src.data.schema import FEATURE_NAMES
from src.model.features import build_features
from src.model.sampling import uniform_oversample_indices


ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "ai4i2020.csv"


class SamplingTests(unittest.TestCase):
    def test_uniform_sampling_reaches_target_without_dropping_negatives(self) -> None:
        y = np.array([0] * 80 + [1] * 20)
        result = uniform_oversample_indices(y, 300, random_state=42)
        sampled = y[result.selected_indices]
        self.assertEqual(int(sampled.sum()), 300)
        self.assertEqual(int((sampled == 0).sum()), 80)
        self.assertEqual(result.info["added_positive"], 280)
        self.assertLessEqual(
            result.info["max_copies_per_source"]
            - result.info["min_copies_per_source"],
            1,
        )

    def test_sampling_is_reproducible(self) -> None:
        y = np.array([0] * 50 + [1] * 11)
        first = uniform_oversample_indices(y, 300, random_state=42)
        second = uniform_oversample_indices(y, 300, random_state=42)
        np.testing.assert_array_equal(
            first.selected_indices,
            second.selected_indices,
        )


class FeatureTests(unittest.TestCase):
    def test_derived_features_and_order(self) -> None:
        source = pd.DataFrame(
            [
                {
                    "Type": "M",
                    "Air temperature [K]": 298.0,
                    "Process temperature [K]": 308.0,
                    "Rotational speed [rpm]": 1200.0,
                    "Torque [Nm]": 40.0,
                    "Tool wear [min]": 100.0,
                }
            ]
        )
        features = build_features(source)
        self.assertEqual(list(features.columns), FEATURE_NAMES)
        self.assertAlmostEqual(features.loc[0, "temperature_difference_k"], 10.0)
        self.assertAlmostEqual(
            features.loc[0, "power_w"],
            40.0 * 1200.0 * 2.0 * np.pi / 60.0,
        )
        self.assertAlmostEqual(features.loc[0, "wear_torque_product"], 4000.0)
        self.assertEqual(int(features.loc[0, "type_M"]), 1)


class SplitTests(unittest.TestCase):
    @unittest.skipUnless(RAW_DATA.exists(), "raw AI4I data is not available")
    def test_split_is_disjoint_and_has_all_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = prepare_dataset(
                RAW_DATA,
                root / "processed",
                root / "docs",
            )
            assignments = pd.read_csv(
                root / "processed" / "split_assignments.csv"
            )
            counts = pd.read_csv(
                root / "processed" / "split_label_counts.csv"
            )
            corrected = pd.read_csv(
                root / "processed" / "ai4i_label_corrected.csv"
            )
            self.assertEqual(summary["rows"], 10_000)
            self.assertEqual(
                summary["label_inconsistencies"]["overall_zero_but_any_mode_one"],
                0,
            )
            self.assertEqual(
                summary["label_inconsistencies"]["overall_one_but_all_modes_zero"],
                0,
            )
            expected_overall = corrected[
                ["TWF", "HDF", "PWF", "OSF", "RNF"]
            ].max(axis=1)
            self.assertTrue(
                (corrected["Machine failure"] == expected_overall).all()
            )
            self.assertEqual(len(assignments), 10_000)
            self.assertEqual(
                set(assignments["split"].unique()),
                {"train", "test"},
            )
            self.assertEqual(int((assignments["split"] == "test").sum()), 2_000)
            self.assertTrue((counts["train_positive"] > 0).all())
            self.assertTrue((counts["test_positive"] > 0).all())


class BundleTests(unittest.TestCase):
    @unittest.skipUnless(
        (ROOT / "models" / "ai4i_maintenance_bundle.joblib").exists(),
        "trained bundle is not available",
    )
    def test_bundle_prediction_contract(self) -> None:
        from src.model.bundle import load_bundle

        bundle = load_bundle(
            ROOT / "models" / "ai4i_maintenance_bundle.joblib"
        )
        result = bundle.predict_record(
            {
                "type": "M",
                "air_temperature_k": 298.9,
                "process_temperature_k": 309.0,
                "rotational_speed_rpm": 1300,
                "torque_nm": 65.0,
                "tool_wear_min": 220,
            },
            explain=False,
        )
        self.assertEqual(set(bundle.targets), {"overall", "HDF", "PWF", "OSF"})
        self.assertEqual(len(result["modes"]), 3)
        self.assertEqual(result["disabled_modes"], ["TWF"])
        self.assertEqual(result["unpredictable_modes"], ["RNF"])
        self.assertEqual(result["low_confidence_modes"], [])
        self.assertNotIn("TWF", {item["code"] for item in result["modes"]})
        for probability in [result["overall"]["probability"]] + [
            item["probability"] for item in result["modes"]
        ]:
            self.assertGreaterEqual(probability, 0.0)
            self.assertLessEqual(probability, 1.0)


if __name__ == "__main__":
    unittest.main()
