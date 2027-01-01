import unittest

from block_budget import allocations, GIB


class BlockBudgetTest(unittest.TestCase):
    def test_padding(self):
        for length, rows in [(1, 1056), (32, 1056), (33, 1088), (512, 1536)]:
            self.assertEqual(allocations(512, length, 100)["rows"], rows)

    def test_budget(self):
        result = allocations(1024, 512, 15*GIB)
        self.assertEqual(result["rows"], 4608)
        self.assertEqual(result["untiled_scores_bytes"], 30*4608*4608*4)
        self.assertEqual(result["bytes"]["reserve"], GIB)
        self.assertLess(result["remaining_for_unmeasured_bytes"], 0)

    def test_unsupported(self):
        for args in [(256, 17, 100), (512, 0, 1), (512, 513, 1), (512, 17, 0)]:
            with self.assertRaises(ValueError):
                allocations(*args)


if __name__ == "__main__":
    unittest.main()
