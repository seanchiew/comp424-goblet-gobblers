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

    def _winner(self, view, last_mover):
        opponent = 3 - last_mover
        for player in (opponent, last_mover):
            own = view[player - 1]
            if own.bit_count() >= self.win_length and any(own & line == line for line in self.lines):
                return player
        return 0

    def _has_moves(self, state, player, view):
        offset = (player - 1) * 3
        for size, targets in enumerate(view[2]):
            if not targets:
                continue
            if state[6 + offset + size]:
                return True
            exposed = view[2][size + 1] if size < 2 else self.playable
            if self.allow_moves and state[offset + size] & exposed:
                return True
        return False

    def _winning_move(self, state, player, view):
        """Exact tactical test: a win must fill a line's single missing cell."""
        own = view[player - 1]
        if own.bit_count() < self.win_length - 1:
            return None
        enemy = view[2 - player]
        targets = 0
        for line in self.lines:
            missing = line & ~own
            if missing and not missing & (missing - 1):
                targets |= missing
        if not targets:
            return None
        offset = (player - 1) * 3
        for size in (2, 1, 0):
            destinations = targets & view[2][size]
            while destinations:
                bit = destinations & -destinations
                destinations ^= bit
                suffix = ((bit.bit_length() - 1) << 5) | (size << 9)
                if state[6 + offset + size]:
                    move = suffix | 16
                    after_enemy = enemy & ~bit
                    if (after_enemy.bit_count() < self.win_length or
                            not any(after_enemy & line == line for line in self.lines)):
                        return move
                exposed = view[2][size + 1] if size < 2 else self.playable
                sources = state[offset + size] & own & exposed if self.allow_moves else 0
                while sources:
                    source = sources & -sources
                    sources ^= source
                    move = suffix | (source.bit_length() - 1)
                    after_own, after_enemy = (own & ~source) | bit, enemy & ~bit
                    for below in range(size - 1, -1, -1):
                        if state[offset + below] & source:
                            after_own |= source
                            break
                        if state[3 - offset + below] & source:
                            after_enemy |= source
                            break
                    if (after_enemy.bit_count() >= self.win_length and
                            any(after_enemy & line == line for line in self.lines)):
                        continue
                    if any(after_own & line == line for line in self.lines):
                        return move
        return None

    def _forced_fork(self, state, player, view, ply):
        """Prove a win after at most one opponent reply and our next move.

        state is AFTER player's move, with ply moves already played. Two
        geometric threats are only a trigger; every legal defence is checked.
        """
        winner = self._winner(view, player)
        if winner:
            return winner == player
        if ply >= constants.MAX_PLIES:
            return False
        opponent = 3 - player
        replies = self._moves(state, opponent, view)
        if not replies:
            if self.allow_moves:
                return True
            return (ply + 2 <= constants.MAX_PLIES and
                    self._winning_move(state, player, view) is not None)
        for index, move in enumerate(replies):
            if index & 7 == 0:
                self._check_time()
            child = self._play(state, opponent, move)
            child_view = self._view(child)
            winner = self._winner(child_view, opponent)
            if winner == player:
                continue
            if winner == opponent or ply + 1 >= constants.MAX_PLIES:
                return False
            if self._winning_move(child, player, child_view) is None:
                return False
        return True

    def _check_time(self):
        """placeholder for time-limit enforcement during search integration"""
        pass

    def _legal_code(self, state, player, view, move):
        src, dest, size = move & 31, (move >> 5) & 15, move >> 9
        if size not in (0, 1, 2) or not view[2][size] & (1 << dest):
            return False
        offset = (player - 1) * 3
        if src == 16:
            return bool(state[6 + offset + size])
        if not self.allow_moves or src >= 16:
            return False
        exposed = view[2][size + 1] if size < 2 else self.playable
        return bool(state[offset + size] & exposed & (1 << src))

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
