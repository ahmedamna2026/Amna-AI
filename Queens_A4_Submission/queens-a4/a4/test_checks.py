import tempfile
import unittest
from pathlib import Path

import pandas as pd

from .build import label_sales, load_sales
from .features import FEATURES, build_features


class TrainingChecks(unittest.TestCase):
    def test_sale_price_and_category(self):
        sales = pd.DataFrame({
            "BOROUGH": [4, 4, 4], "BLOCK": [1, 1, 1], "LOT": [1, 2, 3],
            "BUILDING CLASS CATEGORY": ["01 HOUSE", "02 HOUSE", "04 OTHER"],
            "SALE PRICE": [9999, 10000, 10000], "SALE DATE": ["2025-01-01"] * 3,
        })
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sales.xlsx"
            sales.to_excel(path, startrow=6, index=False)
            eligible = load_sales(path, 2025)
        self.assertEqual(eligible["lot"].tolist(), [2])

    def test_labels_and_windows(self):
        earlier = [{"date": "2024-05-01", "zipcode": "11416", "price": 100,
                    "block": 1, "lot": index} for index in range(20)]
        extras = [
            {"date": "2024-04-30", "zipcode": "11416", "price": 999, "block": 1, "lot": 20},
            {"date": "2024-05-01", "zipcode": "11417", "price": 999, "block": 1, "lot": 21},
            {"date": "2025-05-01", "zipcode": "11416", "price": 100, "block": 1, "lot": 22},
            {"date": "2025-05-01", "zipcode": "11416", "price": 101, "block": 1, "lot": 23},
            {"date": "2025-05-01", "zipcode": "11417", "price": 101, "block": 1, "lot": 24},
        ]
        sales = pd.DataFrame(earlier + extras)
        sales["date"] = pd.to_datetime(sales["date"])
        labeled = label_sales(sales)
        self.assertEqual(labeled["lot"].tolist(), [22, 23])
        self.assertEqual(labeled["comparable_count"].tolist(), [20, 20])
        self.assertEqual(labeled["zip_median"].tolist(), [100, 100])
        self.assertEqual(labeled["label"].tolist(), [0, 1])

    def test_shared_feature_rules(self):
        lot = {"zipcode": 11416.0, "bldgclass": " a1 ", "lotarea": -10,
               "bldgarea": 1344, "unitsres": 1, "yearbuilt": 1920}
        result = build_features(lot, "2025-05-01")
        self.assertEqual(tuple(result), FEATURES)
        self.assertEqual(result["zipcode"], "11416")
        self.assertEqual(result["bldgclass"], "A1")
        self.assertIsNone(result["lotarea"])
        self.assertEqual(result["building_age"], 105)
        for year in (0, 2026, None):
            self.assertIsNone(build_features({**lot, "yearbuilt": year}, "2025-05-01")["building_age"])


if __name__ == "__main__":
    unittest.main()
