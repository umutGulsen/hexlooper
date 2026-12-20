from Hex import Hex


class Grid:
    # Counterclockwise, starting at lower right on screen.
    DIRECTIONS = ((1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1))

    def __init__(self, config):
        radius = config["hex_radius"]
        dy = int(3 ** .5 * radius / 2)
        dx = int(3 * radius)
        cells = {}
        for row, y in enumerate(range(2 * dy, config["height"] - 2 * dy, dy)):
            offset = 1 - row % 2
            for col, x in enumerate(range(int(.6 * dx), config["width"] - 240, dx)):
                q = 2 * col + offset
                axial = q, (row - q + 1) // 2
                cells[axial] = Hex(len(cells), radius, x + offset * 1.5 * radius, y, axial)
        self.hexes = tuple(cells.values())
        self.span = max(1, sum(max(axis) - min(axis) for axis in zip(*cells)))
        offsets = list(self.DIRECTIONS)
        for i, (q, r) in enumerate(self.DIRECTIONS):
            a, b = self.DIRECTIONS[(i + 1) % 6]
            offsets.extend([(2 * q, 2 * r), (q + a, r + b)])
        self.views = [tuple(cells.get((q + a, r + b)) for a, b in offsets)
                      for q, r in cells]
        self.neighbors = [view[:6] for view in self.views]

        self.adjacent = [tuple(c.ix for c in row if c is not None) for row in self.neighbors]

    def at_pixel(self, x, y):
        cell = min(self.hexes, key=lambda h: (h.center_x - x)**2 + (h.center_y - y)**2)
        dx, dy = abs(cell.center_x - x), abs(cell.center_y - y)
        if dy <= 3 ** .5 * cell.r / 2 and dx + dy / 3 ** .5 <= cell.r:
            return cell
        return None
