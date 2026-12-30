# Task 1: Counting islands

Python 3 solution to task 1. An island is a group of `1` cells connected
horizontally or vertically. `0` is water. Diagonal contact does not connect
islands, as demonstrated by the supplied test cases.

## Setup and execution

Requires Python 3.7 or newer and only the standard library. No installation
or third-party dependencies are required. Run shell commands from the
`test-task-ds-engineer` repository root. See the [repository overview](../README.md)
for the other two projects.

```sh
python3 islands/islands.py <<'EOF'
3 3
0 1 0
0 0 0
0 1 1
EOF
```

Expected output:

```text
2
```

Alternatively, save the input to a file and run:

```sh
python3 islands/islands.py < input.txt
```

The first line contains positive integers `M N`. Exactly `M` matrix rows
follow, each containing `N` whitespace-separated integers, all `0` or `1`.
Trailing blank lines are allowed. Invalid input produces an error on stderr
and exit code 2, without a count on stdout. Successful execution prints one
integer and exits with code 0. No maximum dimensions were specified; available
memory limits the supported input size.

## Algorithm and correctness

Scan every cell. When an unvisited land cell is found, increment the count
and use iterative depth-first search to visit its entire island. A stack
holds pending cells. Mark cells as water when adding them to the stack so
each cell is added at most once.

The search follows only land cells sharing an edge, so it never crosses into
a different island. Every cell connected to the starting cell is eventually
reached. Therefore each search visits exactly one island. The full scan starts
exactly one search per island, yielding the correct count.

An explicit stack avoids Python's recursion limit for large islands.

- Time: **O(M × N)**. Every cell is scanned and each land cell has at most
  four neighbors checked. Inspecting all cells is necessary in the worst case.
- Auxiliary space: **O(M × N)** in the worst case for the stack.
- The matrix itself also occupies **O(M × N)** space. Parsing stores one
  row of temporary tokens at a time.

## Function contract

`count_islands(matrix)` accepts a rectangular list of mutable rows containing
integer zeros and ones. It **modifies the matrix in place**, changing all land
to water. Empty matrices return zero. The command-line parser validates input;
direct callers are responsible for meeting the function's preconditions.

To preserve a matrix, pass a row-by-row copy:

```python
# When running Python from the islands directory:
from islands import count_islands

matrix = [[1, 0], [0, 1]]
result = count_islands([row[:] for row in matrix])
assert result == 2
assert matrix == [[1, 0], [0, 1]]
```

## Tests

From the repository root:

```sh
python3 -m unittest discover -s islands -p 'test_*.py' -v
```

Tests cover all three supplied examples (expected counts 2, 3, 2), all-water
and all-land matrices, single cells, empty matrices, single rows and columns,
diagonal contact, edge cells, rings and nested islands, input mutation, large
connected islands, whitespace, malformed input, and command-line output and
exit codes.

## Files

- `islands.py`: island counter, input validation, and command-line entry point.
- `test_islands.py`: standard-library unit and command-line tests.
- `README.md`: setup, assumptions, explanation, and test instructions.

This project is one of three in [test-task-ds-engineer](../README.md).
The original assignment is included at the repository root.
