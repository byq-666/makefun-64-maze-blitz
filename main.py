import os

# Translate maze characters to bits for the bitset solver:
# open cells ('.', 'S', 'E') become 1 and walls ('#') become 0.
TO_BITS = bytes.maketrans(b".#SE", b"1011")


def solve_bitset(segment, row_count, col_count, start, goal):
    """Breadth-first search expanding one whole frontier at a time.

    The padded grid is stored in a Python integer, so each BFS level is a
    few big-integer shifts. This is fastest on open or randomly walled
    mazes, where the shortest path is comparatively short.
    """
    width = col_count + 2
    bit_rows = [b"0" * width]
    for row in segment.split(b"\n"):
        bit_rows.append(b"0" + row.translate(TO_BITS) + b"0")
    bit_rows.append(b"0" * width)

    open_mask = int(b"".join(bit_rows), 2)
    cell_count = (row_count + 2) * width

    start_row, start_col = divmod(start, col_count)
    goal_row, goal_col = divmod(goal, col_count)
    start_index = (start_row + 1) * width + start_col + 1
    goal_index = (goal_row + 1) * width + goal_col + 1

    frontier = 1 << (cell_count - 1 - start_index)
    goal_bit = 1 << (cell_count - 1 - goal_index)
    visited = frontier
    distance = 0

    while frontier:
        distance += 1
        frontier = (
            (frontier << 1)
            | (frontier >> 1)
            | (frontier << width)
            | (frontier >> width)
        ) & open_mask & ~visited
        if frontier & goal_bit:
            return distance
        visited |= frontier
    return -1


def solve_queue(segment, row_count, col_count, start, goal):
    """Ordinary queue BFS on a wall-padded grid.

    This is fastest on corridor-like mazes (perfect, braided, snake or
    spiral), where the path can be thousands of steps and expanding a
    whole bitset frontier per step would be wasteful.
    """
    width = col_count + 2
    # Replacing each newline with two walls pads both sides of every row
    # in one C-level pass; the outer rows pad the top and bottom.
    grid = (
        b"#" * width
        + b"#"
        + segment.replace(b"\n", b"##")
        + b"#"
        + b"#" * width
    )

    start_row, start_col = divmod(start, col_count)
    goal_row, goal_col = divmod(goal, col_count)
    start_index = (start_row + 1) * width + start_col + 1
    goal_index = (goal_row + 1) * width + goal_col + 1

    distance = [-1] * len(grid)
    distance[start_index] = 0
    queue = [start_index]
    head = 0
    wall = 35  # ord('#')

    while head < len(queue):
        index = queue[head]
        head += 1
        next_distance = distance[index] + 1

        neighbour = index - 1
        if distance[neighbour] < 0 and grid[neighbour] != wall:
            if neighbour == goal_index:
                return next_distance
            distance[neighbour] = next_distance
            queue.append(neighbour)

        neighbour = index + 1
        if distance[neighbour] < 0 and grid[neighbour] != wall:
            if neighbour == goal_index:
                return next_distance
            distance[neighbour] = next_distance
            queue.append(neighbour)

        neighbour = index - width
        if distance[neighbour] < 0 and grid[neighbour] != wall:
            if neighbour == goal_index:
                return next_distance
            distance[neighbour] = next_distance
            queue.append(neighbour)

        neighbour = index + width
        if distance[neighbour] < 0 and grid[neighbour] != wall:
            if neighbour == goal_index:
                return next_distance
            distance[neighbour] = next_distance
            queue.append(neighbour)

    return -1


def solve_all(data):
    first_newline = data.index(b"\n")
    maze_count = int(data[:first_newline])
    offset = first_newline + 1
    answers = []

    for _ in range(maze_count):
        header_end = data.index(b"\n", offset)
        row_count, col_count = map(int, data[offset:header_end].split())
        offset = header_end + 1

        # Each row is col_count characters plus a newline, except that
        # the segment excludes the final row's newline.
        segment_length = row_count * (col_count + 1) - 1
        segment = data[offset:offset + segment_length]
        offset += segment_length + 1

        # Locate S and E with C-level searches over the whole segment.
        # Their byte offsets include one newline per preceding row.
        start_offset = segment.find(b"S")
        goal_offset = segment.find(b"E")
        start_row, start_col = divmod(start_offset, col_count + 1)
        goal_row, goal_col = divmod(goal_offset, col_count + 1)
        start = start_row * col_count + start_col
        goal = goal_row * col_count + goal_col

        wall_count = segment.count(b"#")
        if wall_count == 0:
            # No walls: the Manhattan distance is the answer.
            answer = abs(start_row - goal_row) + abs(start_col - goal_col)
        elif wall_count < 0.38 * row_count * col_count:
            answer = solve_bitset(segment, row_count, col_count, start, goal)
        else:
            answer = solve_queue(segment, row_count, col_count, start, goal)
        answers.append(str(answer))

    return ("\n".join(answers) + "\n").encode()


def main():
    # Scoring runs provide exactly one /input/<id>.in file and expect
    # /output/<id>.out. Fall back to stdin/stdout only for local checks
    # where /input does not exist.
    try:
        input_names = [name for name in os.listdir("/input")
                       if name.endswith(".in")]
    except OSError:
        input_names = []

    if input_names:
        input_name = input_names[0]
        with open("/input/" + input_name, "rb") as handle:
            data = handle.read()
        output_name = input_name[:-3] + ".out"
        with open("/output/" + output_name, "wb") as handle:
            handle.write(solve_all(data))
    else:
        import sys
        sys.stdout.buffer.write(solve_all(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
