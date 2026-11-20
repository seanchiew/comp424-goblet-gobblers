from agents.agent import Agent
from store import register_agent
from helpers import Move, LINES, get_valid_moves
import constants


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.eval_style = "mobility"
        self.eval_cache = {}
        self.tt = {}
        self.pv_moves = {}

    def _setup(self, board):
        self.allow_moves = constants.ALLOW_MOVES
        self.win_length = constants.WIN_LENGTH
        self.playable = 0
        for cell, stack in enumerate(board.reshape(-1, constants.NUM_SIZES)):
            if int(stack[0]) != constants.OBSTACLE:
                self.playable |= 1 << cell
        self.lines = tuple(
            sum(1 << (r * constants.BOARD_SIZE + c) for r, c in line)
            for line in LINES[self.win_length]
            if all(self.playable & (1 << (r * constants.BOARD_SIZE + c))
                   for r, c in line)
        )
        self.cell_weights = tuple(sum(bool(line & (1 << cell)) for line in self.lines)
                                  for cell in range(16))
        context = (self.playable, self.win_length, self.allow_moves, self.eval_style)
        if context != getattr(self, "eval_context", None):
            self.eval_cache.clear()
            self.tt.clear()
            self.pv_moves.clear()
            self.eval_context = context

    @staticmethod
    def _encode(board, reserves):
        pieces = [0] * 6
        for cell, stack in enumerate(board.reshape(-1, constants.NUM_SIZES)):
            for size, owner in enumerate(stack):
                if owner == 1 or owner == 2:
                    pieces[(int(owner) - 1) * 3 + size] |= 1 << cell
        return tuple(pieces) + tuple(int(x) for x in reserves[1:].flat)

    @staticmethod
    def _decode(move):
        src, dest, size = move & 31, (move >> 5) & 15, move >> 9
        return Move(None if src == 16 else divmod(src, constants.BOARD_SIZE),
                    divmod(dest, constants.BOARD_SIZE), size)

    def _view(self, state):
        a, b, c, d, e, f = state[:6]
        large = c | f
        upper = large | b | e
        one = c | (b & ~large) | (a & ~upper)
        two = f | (e & ~large) | (d & ~upper)
        return one, two, (self.playable & ~(one | two),
                          self.playable & ~upper, self.playable & ~large)

    def _moves(self, state, player, view):
        offset = (player - 1) * 3
        own = view[player - 1]
        result = []
        for size, targets in enumerate(view[2]):
            if not targets:
                continue
            exposed = view[2][size + 1] if size < 2 else self.playable
            sources = state[offset + size] & own & exposed if self.allow_moves else 0
            source_codes = [16] if state[6 + offset + size] else []
            while sources:
                bit = sources & -sources
                sources ^= bit
                source_codes.append(bit.bit_length() - 1)
            while targets:
                bit = targets & -targets
                targets ^= bit
                suffix = ((bit.bit_length() - 1) << 5) | (size << 9)
                result.extend(suffix | src for src in source_codes)
        return result

    @staticmethod
    def _play(state, player, move):
        src, dest, size = move & 31, (move >> 5) & 15, move >> 9
        index = (player - 1) * 3 + size
        child = list(state)
        child[index] |= 1 << dest
        if src == 16:
            child[index + 6] -= 1
        else:
            child[index] ^= 1 << src
        return tuple(child)

    def step(self, board, reserves, player, opponent):
        self._setup(board)
        state = self._encode(board, reserves)
        view = self._view(state)
        legal = get_valid_moves(board, reserves, player)
        for code in self._moves(state, player, view):
            candidate = self._decode(code)
            if candidate in legal:
                return candidate
        return legal[0]
