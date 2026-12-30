"""Count four-directionally connected islands in a binary matrix."""

import sys


def count_islands(matrix):
    """Return the island count, replacing all visited land with zero.

    The caller must supply a rectangular list of mutable rows containing
    only integers 0 and 1. Empty matrices are supported. Connectivity is
    horizontal and vertical only. Runtime and worst-case auxiliary space
    are O(rows * columns).
    """
    if not matrix:
        return 0
    rows, columns = len(matrix), len(matrix[0])
    count = 0
    for row in range(rows):
        for column in range(columns):
            if matrix[row][column] != 1:
                continue
            count += 1
            matrix[row][column] = 0
            stack = [(row, column)]
            while stack:
                current_row, current_column = stack.pop()
                for next_row, next_column in (
                    (current_row - 1, current_column),
                    (current_row + 1, current_column),
                    (current_row, current_column - 1),
                    (current_row, current_column + 1),
                ):
                    if (0 <= next_row < rows and 0 <= next_column < columns
                            and matrix[next_row][next_column] == 1):
                        # Mark on discovery so each land cell is pushed once.
                        matrix[next_row][next_column] = 0
                        stack.append((next_row, next_column))
    return count


def read_matrix(stream):
    """Read and validate dimensions and exactly M rows from a text stream.

    Dimensions must be positive. Each row must contain N binary integers.
    Trailing whitespace is permitted, but extra data is rejected.
    """
    dimensions = stream.readline().split()
    if len(dimensions) != 2:
        raise ValueError("first line must contain two integers: M N")
    try:
        rows, columns = map(int, dimensions)
    except ValueError:
        raise ValueError("dimensions must be integers") from None
    if rows <= 0 or columns <= 0:
        raise ValueError("dimensions must be positive")

    matrix = []
    for index in range(rows):
        values = stream.readline().split()
        if len(values) != columns:
            raise ValueError("row {} must contain {} values".format(index + 1, columns))
        try:
            row = [int(value) for value in values]
        except ValueError:
            raise ValueError("row {} must contain binary integers".format(index + 1)) from None
        if any(value not in (0, 1) for value in row):
            raise ValueError("row {} must contain only 0 or 1".format(index + 1))
        matrix.append(row)
    if any(line.strip() for line in stream):
        raise ValueError("unexpected data after the matrix")
    return matrix


def main():
    """Print one count on success, or a diagnostic to stderr on bad input."""
    try:
        matrix = read_matrix(sys.stdin)
    except ValueError as error:
        print("Error: {}".format(error), file=sys.stderr)
        return 2
    print(count_islands(matrix))
    return 0


if __name__ == "__main__":
    sys.exit(main())
