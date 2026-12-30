"""Behavioral and command-line tests; run with unittest discovery."""

import io
from pathlib import Path
import subprocess
import sys
import unittest

from islands import count_islands, read_matrix


class CountIslandsTests(unittest.TestCase):
    def test_supplied_examples(self):
        examples = [
            ([[0, 1, 0], [0, 0, 0], [0, 1, 1]], 2),
            ([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], 3),
            ([[0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1]], 2),
        ]
        for matrix, expected in examples:
            with self.subTest(matrix=matrix):
                self.assertEqual(count_islands(matrix), expected)

    def test_edge_cases(self):
        cases = [
            ([], 0), ([[]], 0), ([[0]], 0), ([[1]], 1),
            ([[0, 0], [0, 0]], 0), ([[1, 1], [1, 1]], 1),
            ([[1, 1, 0, 1, 0, 1]], 3),
            ([[1], [1], [0], [1], [0], [1]], 3),
            ([[1, 0, 1], [0, 1, 0], [1, 0, 1]], 5),
            ([[1, 1, 1], [1, 0, 1], [1, 1, 1]], 1),
            ([[1, 0, 1], [0, 0, 0], [1, 0, 1]], 4),
            # A land cell inside a water moat is separate from the outer ring.
            ([[1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 0, 1, 0, 1],
              [1, 0, 0, 0, 1], [1, 1, 1, 1, 1]], 2),
        ]
        for matrix, expected in cases:
            with self.subTest(matrix=matrix):
                self.assertEqual(count_islands(matrix), expected)

    def test_consumes_land(self):
        matrix = [[1, 0, 1], [1, 1, 0]]
        self.assertEqual(count_islands(matrix), 2)
        self.assertEqual(matrix, [[0, 0, 0], [0, 0, 0]])
        self.assertEqual(count_islands(matrix), 0)

    def test_large_connected_island_without_recursion(self):
        self.assertEqual(count_islands([[1] * 200 for _ in range(200)]), 1)
        self.assertEqual(count_islands([[1] * 5000]), 1)


class InputTests(unittest.TestCase):
    def test_whitespace_and_no_final_newline(self):
        for text in ("2 3\n1 0 1\n0 1 0", " 2\t3 \n1  0 1\n0\t1 0\n\n  \n"):
            with self.subTest(text=text):
                self.assertEqual(read_matrix(io.StringIO(text)), [[1, 0, 1], [0, 1, 0]])

    def test_invalid_input(self):
        cases = ["", "2\n", "1 1 1\n", "x 2\n", "0 2\n", "-1 2\n",
                 "2 0\n", "1 2\n1\n", "1 1\n1 0\n", "2 1\n1\n",
                 "1 1\nx\n", "1 1\n2\n", "1 1\n-1\n", "1 1\n1.0\n",
                 "1 1\n1\n0\n"]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    read_matrix(io.StringIO(text))


class CommandLineTests(unittest.TestCase):
    def run_script(self, text):
        return subprocess.run(
            [sys.executable, str(Path(__file__).with_name("islands.py"))],
            input=text, text=True, capture_output=True, check=False,
        )

    def test_success(self):
        result = self.run_script("3 3\n0 1 0\n0 0 0\n0 1 1\n")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "2\n")
        self.assertEqual(result.stderr, "")

    def test_failure(self):
        result = self.run_script("1 1\n2\n")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("only 0 or 1", result.stderr)


if __name__ == "__main__":
    unittest.main()
