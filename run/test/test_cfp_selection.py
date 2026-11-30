"""Check reference selection is independent of feature-file row order."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fns.cfp_selection_fns import selectReferenceIDs


class ReferenceSelectionTests(unittest.TestCase):
    def select(self, contents, train=(1, 2, 3), target=(3, 2, 1)):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.csv"
            path.write_text(contents, encoding="utf-8")
            return selectReferenceIDs(train, target, path)

    def test_same_reference_order_across_experiments(self):
        contents = "ID,other\n3,a\n1,b\n"
        first = self.select(contents)
        second = self.select(contents, train=(2, 1, 3, 4), target=(1, 3, 2))
        self.assertEqual(first, ([3, 1], [3, 1]))
        self.assertEqual(first, second)

    def test_missing_ids_fail_in_either_input(self):
        for train, target in [((1,), (1, 2)), ((1, 2), (1,))]:
            with self.assertRaisesRegex(ValueError, "missing"):
                self.select("ID\n1\n2\n", train, target)

    def test_invalid_reference_fails(self):
        for contents in ("other\n1\n", "ID\n", "ID\n1\n1\n", "ID,other\n,x\n"):
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                self.select(contents)

    def test_duplicate_input_ids_fail(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            self.select("ID\n1\n", train=(1, 1))

    def test_numeric_and_string_indices(self):
        self.assertEqual(
            self.select("ID\n2\n1\n", target=("1", "2", "3")),
            ([2, 1], ["2", "1"]),
        )


if __name__ == "__main__":
    unittest.main()
