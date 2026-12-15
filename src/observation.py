import numpy as np


LOCAL_CHANNELS = 6
VIEW_SIZE = 18
GLOBAL_SIZE = 7
INPUT_SIZE = LOCAL_CHANNELS * VIEW_SIZE + GLOBAL_SIZE


def observe(game, player):
    local = np.zeros((LOCAL_CHANNELS, VIEW_SIZE))
    others = [] if game.game_mode == "coexist" else [p for p in game.players if p is not player]
    for i, cell in enumerate(game.grid.views[player.pos]):
        if cell is None:
            local[2, i] = 1
            continue
        local[0, i] = cell.ix == player.nest
        local[1, i] = cell.ix != player.nest and cell.ix in player.track
        for other in others:
            if cell.ix in other.track:
                local[3, i] = 1
            if cell.ix == other.pos:
                local[4, i] = 1
            if cell.ix == other.nest:
                local[5, i] = 1

    q, r = game.hex_list[player.pos].axial
    nq, nr = game.hex_list[player.nest].axial
    dq, dr = nq - q, nr - r
    distance = max(abs(dq), abs(dr), abs(dq + dr))
    span = game.grid.span
    limit = game.turn_limit or len(game.hex_list)
    bound = max(1, limit * (limit - 1) / 2)
    remaining = (limit - game.turn) / limit if game.turn_limit else 1
    context = [dq / span, dr / span, distance / span, (len(player.track) - 1) / limit,
               player.track_score / bound, player.score / bound, remaining]
    return np.concatenate((local.ravel(), context)).reshape(INPUT_SIZE, 1)
