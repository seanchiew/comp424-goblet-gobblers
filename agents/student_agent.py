"""Time-bounded alpha-beta agent. This is the complete submission file.

The search uses six bitboards, retaining covered pieces, and exact one-move
win detection. No framework state is changed and no external data is needed.
"""
import time

from agents.agent import Agent
from store import register_agent
from helpers import Move, LINES, get_valid_moves
import constants


_MATE = 100000
_INFINITY = 200000


class _SearchTimeout(Exception):
    """Unwind an incomplete iteration without losing the last completed one."""


class _ProvenFork(Exception):
    """End root search after proving a win against every legal response."""


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.turn = 0
        self.time_budget = 1.60
        self.max_depth = 64
        self.use_ordering = True
        self.use_tt = True
        self.quiescence_depth = 1
        self.use_pvs = True
        self.use_history = True
        self.use_killers = True
        self.persist_tt = True
        self.repetition_mode = "escape"
        self.use_lmr = False
        self.eval_style = "mobility"
        self.use_forks = True
        self.lazy_pv = True
        self.lazy_generate = True
        self.durable_tt = True
        self.tt_capacity = 100000
        self.pv_moves = {}
        self.use_eval_cache = True
        self.eval_cache = {}
        self.eval_cache_hits = 0
        self.seen_roots = {}
        self.history = [[0] * 1536 for _ in range(3)]
        self.killers = {}
        self.visits = {}
        self.tt = {}
        self.last_stats = {}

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
                # A source cannot be a destination: it already has this size.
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

    def _evaluate(self, state, player, view):
        if not self.use_eval_cache:
            return self._static_evaluate(state, player, view)
        value = self.eval_cache.get(state)
        if value is None:
            value = self._static_evaluate(state, 1, view)
            if len(self.eval_cache) < 50000:
                self.eval_cache[state] = value
        else:
            self.eval_cache_hits += 1
        return value if player == 1 else -value

    def _static_evaluate(self, state, player, view):
        """Visible control, reserve flexibility, and coverable line potential."""
        if self.eval_style:
            return EVALUATIONS[self.eval_style](state, player, view, self.lines, self.win_length)
        one, two = view[:2]
        score = 16 * (one.bit_count() - two.bit_count())
        score += 5 * ((state[1] & view[2][2]).bit_count() -
                      (state[4] & view[2][2]).bit_count())
        score += 12 * (state[2].bit_count() - state[5].bit_count())
        score += (2 * (state[6] - state[9]) + 7 * (state[7] - state[10]) +
                  14 * (state[8] - state[11]))
        weights = (0, 5, 28, 140, 1600)
        for line in self.lines:
            n1, n2 = (one & line).bit_count(), (two & line).bit_count()
            # A large enemy piece cannot be gobbled; smaller blockers can.
            if not line & state[5]:
                score += weights[n1] // (1 + 2 * n2)
            if not line & state[2]:
                score -= weights[n2] // (1 + 2 * n1)
        return score if player == 1 else -score

    def _threat_targets(self, view, player):
        own = view[player - 1]
        if own.bit_count() < self.win_length - 1:
            return 0
        targets = 0
        for line in self.lines:
            missing = line & ~own
            if missing and not missing & (missing - 1):
                targets |= missing
        return targets & view[2][2]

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
        if time.perf_counter() >= self.deadline:
            raise _SearchTimeout

    def _ordered(self, state, player, view, preferred):
        moves = self._moves(state, player, view)
        self.generated += len(moves)
        children = []
        for move in moves:
            child = self._play(state, player, move)
            child_view = self._view(child)
            score = self._evaluate(child, player, child_view) if self.use_ordering else 0
            if move == preferred:
                score += 10 * _MATE
            children.append((score, move, child, child_view))
        if self.use_ordering or preferred is not None:
            children.sort(key=lambda item: item[0], reverse=True)
        return children

    def _move_order(self, state, player, view, preferred, ply):
        """Order integer moves; construct and evaluate children only on demand."""
        if self.lazy_generate and self.use_ordering and self.lazy_pv:
            # A cutoff after a cached/killer move needs no remaining move list.
            yielded = set()
            for move in (preferred,) + tuple(self.killers.get(ply, ()) if self.use_killers else ()):
                if move is not None and move not in yielded and self._legal_code(state, player, view, move):
                    yielded.add(move)
                    self.generated += 1
                    yield move
        else:
            yielded = set()
        moves = self._moves(state, player, view)
        if yielded:
            moves = [move for move in moves if move not in yielded]
        self.generated += len(moves)
        if not self.use_ordering:
            if preferred in moves:
                moves.remove(preferred)
                moves.insert(0, preferred)
            yield from moves
            return
        killers = self.killers.get(ply, ()) if self.use_killers else ()
        if self.lazy_pv:
            for move in (preferred,) + tuple(killers):
                if move is not None and move in moves:
                    moves.remove(move)
                    yield move
        history = self.history[player]
        own, enemy = view[player - 1], view[2 - player]
        weights = self.cell_weights
        offset = (player - 1) * 3
        scored = []
        for move in moves:
            if move == preferred:
                score = 10000000
            elif move in killers:
                score = 5000000 - killers.index(move)
            else:
                src, dest, size = move & 31, (move >> 5) & 15, move >> 9
                dest_bit = 1 << dest
                score = history[move] if self.use_history else 0
                score += 16 * weights[dest] + (80 if src == 16 else -16 * weights[src])
                score += 256 if enemy & dest_bit else (-100 if own & dest_bit else 0)
                score -= size * 4
                if src != 16:
                    source = 1 << src
                    for below in range(size - 1, -1, -1):
                        if state[offset + below] & source:
                            score += 128
                            break
                        if state[3 - offset + below] & source:
                            score -= 192
                            break
            scored.append((score, move))
        scored.sort(key=lambda item: item[0], reverse=True)
        for _, move in scored:
            yield move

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

    def _tt_key(self, state, player, depth, ply, qleft):
        # Exact depth prevents a deeper cached subtree from silently extending
        # a shallower node's horizon past the bound used to ignore the cap.
        far = self.allow_moves and constants.MAX_PLIES - ply > max(0, depth) + qleft + 1
        return (state, player, -1 if far else ply, qleft, depth)

    @staticmethod
    def _relative_score(value, ply):
        return value + ply if value > _MATE // 2 else value - ply if value < -_MATE // 2 else value

    @staticmethod
    def _absolute_score(value, ply):
        return value - ply if value > _MATE // 2 else value + ply if value < -_MATE // 2 else value

    def _search(self, state, player, depth, alpha, beta, ply, qleft, view=None):
        self.nodes += 1
        if self.nodes & 63 == 0:
            self._check_time()
        if view is None:
            view = self._view(state)
        winner = self._winner(view, 3 - player)
        if winner:
            return (_MATE - ply) if winner == player else (ply - _MATE)
        if ply >= constants.MAX_PLIES:
            return 0
        if not self._has_moves(state, player, view):
            if self.allow_moves:
                return ply - _MATE
            if not self._has_moves(state, 3 - player, view):
                return 0
            return -self._search(state, 3 - player, depth - 1, -beta, -alpha,
                                 ply + 1, qleft, view)
        winning = self._winning_move(state, player, view)
        if winning is not None:
            return _MATE - ply - 1
        key = self._tt_key(state, player, depth, ply, qleft) if self.durable_tt else (state, player, ply, qleft)
        if depth <= 0:
            # Extend only positions where a real one-move threat must be met.
            if qleft <= 0 or self._winning_move(state, 3 - player, view) is None:
                self.leaves += 1
                return self._evaluate(state, player, view)
            qleft -= 1
            self.extensions += 1
        entry = self.tt.get(key) if self.use_tt else None
        preferred = self.pv_moves.get((state, player)) if self.durable_tt else None
        alpha_original, beta_original = alpha, beta
        if entry:
            previous_depth, value, flag, preferred = entry[:4]
            if self.durable_tt:
                value = self._absolute_score(value, ply)
            if previous_depth == depth or (not self.durable_tt and previous_depth >= depth):
                self.tt_hits += 1
                if self.durable_tt and entry[4] != self.turn:
                    self.tt[key] = entry[:4] + (self.turn,)
                if flag == 0:
                    return value
                if flag == 1:
                    alpha = max(alpha, value)
                else:
                    beta = min(beta, value)
                if alpha >= beta:
                    return value
        moves = self._move_order(state, player, view, preferred, ply)
        best, best_move = -_INFINITY, None
        for index, move in enumerate(moves):
            child = self._play(state, player, move)
            child_view = self._view(child)
            next_depth = depth - 1
            reduced = (self.use_lmr and depth >= 3 and index >= 5 and
                       move != preferred and not view[2 - player] & (1 << ((move >> 5) & 15)) and
                       view[player - 1].bit_count() < self.win_length - 1 and
                       view[2 - player].bit_count() < self.win_length - 1)
            if index and (self.use_pvs or reduced):
                value = -self._search(child, 3 - player, next_depth - int(reduced),
                                      -alpha - 1, -alpha, ply + 1, qleft, child_view)
                if reduced and value > alpha:
                    value = -self._search(child, 3 - player, next_depth,
                                          -alpha - 1, -alpha, ply + 1, qleft, child_view)
                if alpha < value < beta:
                    value = -self._search(child, 3 - player, next_depth, -beta, -alpha,
                                          ply + 1, qleft, child_view)
            else:
                value = -self._search(child, 3 - player, next_depth, -beta, -alpha,
                                      ply + 1, qleft, child_view)
            if value > best:
                best, best_move = value, move
            alpha = max(alpha, value)
            if alpha >= beta:
                self.cutoffs += 1
                if self.use_killers:
                    old = self.killers.get(ply, ())
                    self.killers[ply] = (move,) + tuple(m for m in old if m != move)[:1]
                if self.use_history:
                    self.history[player][move] = min(100000, self.history[player][move] + max(1, depth) ** 2)
                break
        if self.use_tt and (len(self.tt) < self.tt_capacity or key in self.tt):
            flag = 2 if best <= alpha_original else (1 if best >= beta_original else 0)
            if self.durable_tt:
                self.tt[key] = (depth, self._relative_score(best, ply), flag, best_move, self.turn)
                if len(self.pv_moves) < 40000 or (state, player) in self.pv_moves:
                    self.pv_moves[(state, player)] = best_move
            else:
                self.tt[key] = (depth, best, flag, best_move)
        return best

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        self.deadline = start + min(self.time_budget, constants.STEP_TIME_LIMIT * 0.80)
        legal = get_valid_moves(board, reserves, player)
        fallback = legal[0]  # The referee calls step only when a legal move exists.
        self._setup(board)
        state = self._encode(board, reserves)
        view = self._view(state)
        repeated = self.seen_roots.get(state, 0) > 0
        self.seen_roots[state] = self.seen_roots.get(state, 0) + 1
        # With movement enabled there are no passes. In the placement-only
        # variant, every earlier successful turn placed exactly one piece.
        if self.allow_moves:
            ply = 2 * self.turn + player - 1
        else:
            ply = sum(piece.bit_count() for piece in state[:6])
        self.turn += 1
        if not self.persist_tt:
            self.tt = {}
            self.pv_moves = {}
        elif self.durable_tt:
            if len(self.tt) > self.tt_capacity * 0.8:
                self.tt = {key: value for key, value in self.tt.items()
                           if value[4] >= self.turn - 2 and (key[2] < 0 or key[2] >= ply)}
                if len(self.tt) > self.tt_capacity * 0.8:
                    self.tt = dict(list(self.tt.items())[-self.tt_capacity // 2:])
            if len(self.pv_moves) >= 40000:
                self.pv_moves.clear()
        elif len(self.tt) > 45000:
            self.tt = {key: value for key, value in self.tt.items() if key[2] >= ply}
            if len(self.tt) > 45000:
                self.tt.clear()
        self.killers = {}
        if self.use_history:
            self.history = [[value // 2 for value in row] for row in self.history]
        self.nodes = self.generated = self.leaves = 0
        self.eval_cache_hits = 0
        if len(self.eval_cache) >= 50000:
            self.eval_cache = dict(list(self.eval_cache.items())[-25000:])
        self.cutoffs = self.tt_hits = self.extensions = 0
        self.forks_proved = 0
        completed_depth, score = 0, 0
        best = None
        winning = self._winning_move(state, player, view)
        if winning is not None:
            best, score = winning, _MATE - ply - 1
        else:
            try:
                children = self._ordered(state, player, view, None)
                if self.repetition_mode == "order":
                    children.sort(key=lambda item: (item[0], -self.visits.get(item[2], 0)), reverse=True)
                # Finish a cheap exact safety pass before any deep search.
                safe = []
                for item in children:
                    self._check_time()
                    _, move, child, child_view = item
                    winner = self._winner(child_view, player)
                    if winner == opponent:
                        continue
                    if ply + 1 >= constants.MAX_PLIES or self._winning_move(child, opponent, child_view) is None:
                        safe.append(item)
                        if best is None:
                            best = move
                if not safe:
                    safe = children
                if best is None:
                    best = safe[0][1]
                if self.use_forks:
                    for _, move, child, child_view in safe:
                        targets = self._threat_targets(child_view, player)
                        if targets and targets & (targets - 1):
                            if self._forced_fork(child, player, child_view, ply + 1):
                                best, score = move, _MATE - ply - 3
                                self.forks_proved = 1
                                raise _ProvenFork
                for depth in range(1, min(self.max_depth, constants.MAX_PLIES - ply) + 1):
                    self._check_time()
                    alpha, candidate, iteration_score = -_INFINITY, best, -_INFINITY
                    if self.repetition_mode == "escape" and repeated:
                        # Ordering changes only. Bound-equal later moves never
                        # displace the first exact score in a completed search.
                        ordered = sorted(safe, key=lambda item: (
                            -self.visits.get(item[2], 0), item[1] == best), reverse=True)
                    else:
                        ordered = sorted(safe, key=lambda item: item[1] == best, reverse=True)
                    for index, (_, move, child, child_view) in enumerate(ordered):
                        self._check_time()
                        if index and self.use_pvs:
                            value = -self._search(child, opponent, depth - 1,
                                                  -alpha - 1, -alpha, ply + 1,
                                                  self.quiescence_depth, child_view)
                            if value > alpha:
                                value = -self._search(child, opponent, depth - 1,
                                                      -_INFINITY, -alpha, ply + 1,
                                                      self.quiescence_depth, child_view)
                        else:
                            value = -self._search(child, opponent, depth - 1,
                                                  -_INFINITY, -alpha, ply + 1,
                                                  self.quiescence_depth, child_view)
                        if value > iteration_score:
                            iteration_score, candidate = value, move
                        alpha = max(alpha, value)
                    best, score, completed_depth = candidate, iteration_score, depth
                    if abs(score) > _MATE // 2:
                        break
            except (_SearchTimeout, _ProvenFork):
                pass
        self.last_stats = {
            "depth": completed_depth, "nodes": self.nodes,
            "generated": self.generated, "leaves": self.leaves,
            "cutoffs": self.cutoffs, "tt_hits": self.tt_hits,
            "extensions": self.extensions, "tt_entries": len(self.tt),
            "score": score, "seconds": time.perf_counter() - start,
            "forks_proved": self.forks_proved,
            "eval_cache_hits": self.eval_cache_hits,
            "eval_cache_entries": len(self.eval_cache),
        }
        move = self._decode(best) if best is not None else fallback
        if best is not None:
            chosen = self._play(state, player, best)
            self.visits[chosen] = self.visits.get(chosen, 0) + 1
        # This boundary check also protects against accidental encoding errors.
        return move if move in legal else fallback


def _can_fill(missing, line, sources, reserves, destinations, friendly_under):
    """Cheap near-line feasibility, excluding moves that vacate that line.

This deliberately does not claim a winning move: lifting a source outside
the line might uncover an opposing win. The search must verify the complete
move with the actual opponent-first terminal rule.
    """
    for size in (2, 1, 0):
        if missing & destinations[size]:
            if reserves[size]:
                return True
            if sources[size] & (~line | friendly_under[size]):
                return True
    return False


def _score(state, player, view, lines, win_length, style):
    a, b, c, d, e, f, rs, rm, rl, os, om, ol = state
    one, two, destinations = view
    empty, no_medium, no_large = destinations
    small1, medium1 = a & no_medium, b & no_large
    small2, medium2 = d & no_medium, e & no_large
    if constants.ALLOW_MOVES:
        sources1, sources2 = (small1, medium1, c), (small2, medium2, f)
    else:
        sources1 = sources2 = (0, 0, 0)
    reserve1, reserve2 = (rs, rm, rl), (os, om, ol)
    largest1 = (2 if rl or sources1[2] else
                1 if rm or sources1[1] else 0 if rs or sources1[0] else -1)
    largest2 = (2 if ol or sources2[2] else
                1 if om or sources2[1] else 0 if os or sources2[0] else -1)
    reachable1 = destinations[largest1] if largest1 >= 0 else 0
    reachable2 = destinations[largest2] if largest2 >= 0 else 0

    # A friendly under-piece lets a top piece move within a line while
    # preserving ownership of its source. A medium hides a small; a large
    # exposes a medium first, or a small only if neither medium is present.
    mediums = b | e
    friendly1 = (0, a, b | (a & ~mediums))
    friendly2 = (0, d, e | (d & ~mediums))
    reveal2 = (medium1 & d) | (c & (e | (d & ~mediums)))
    reveal1 = (medium2 & a) | (f & (b | (a & ~mediums)))

    if style == 0:  # Balanced: feasible lines and durable control.
        visible_weight, medium_weight, large_weight = 14, 6, 16
        reserve_weights, secure_weight = (2, 6, 13), 5
        weights = (0, 5, 30, 165, 2200) if win_length == 4 else (0, 12, 150, 2200)
        threat_weight, fork_weight, risk_weight = 22, 70, 20
    elif style == 1:  # Pressure: strong line acceleration, less reserve hoarding.
        visible_weight, medium_weight, large_weight = 9, 5, 15
        reserve_weights, secure_weight = (1, 4, 9), 3
        weights = (0, 4, 38, 235, 3000) if win_length == 4 else (0, 10, 215, 3000)
        threat_weight, fork_weight, risk_weight = 30, 125, 12
    else:  # Mobility: exposed control, usable sources and exposure-risk penalties.
        visible_weight, medium_weight, large_weight = 14, 5, 15
        reserve_weights, secure_weight = (2, 7, 14), 7
        weights = (0, 5, 27, 145, 2200) if win_length == 4 else (0, 10, 135, 2200)
        threat_weight, fork_weight, risk_weight = 18, 55, 34

    score = visible_weight * (one.bit_count() - two.bit_count())
    score += medium_weight * (medium1.bit_count() - medium2.bit_count())
    score += large_weight * (c.bit_count() - f.bit_count())
    score += (reserve_weights[0] * (rs - os) + reserve_weights[1] * (rm - om)
              + reserve_weights[2] * (rl - ol))
    score += secure_weight * ((one & ~reachable2).bit_count()
                              - (two & ~reachable1).bit_count())

    threats1 = threats2 = risk1 = risk2 = 0
    # A shared coverable owned cell can neutralize several apparent threats
    # in one action. Do not give that pattern the full distinct-target bonus.
    common1, common2 = one & reachable2, two & reachable1
    for line in lines:
        own1, own2 = one & line, two & line
        n1, n2 = own1.bit_count(), own2.bit_count()
        # A blocker only counts as coverable if this player has an accessible
        # piece large enough. This is optimistic about pins, not a proof.
        if not own2 & ~reachable1:
            score += weights[n1] // (1 + 2 * n2)
        if not own1 & ~reachable2:
            score -= weights[n2] // (1 + 2 * n1)

        if n1 == win_length - 1:
            missing = line & ~one
            if missing & reveal1:
                risk2 |= missing
            if _can_fill(missing, line, sources1, reserve1, destinations, friendly1):
                threats1 |= missing
                common1 &= line
        if n2 == win_length - 1:
            missing = line & ~two
            if missing & reveal2:
                risk1 |= missing
            if _can_fill(missing, line, sources2, reserve2, destinations, friendly2):
                threats2 |= missing
                common2 &= line

    count1, count2 = threats1.bit_count(), threats2.bit_count()
    score += threat_weight * (count1 - count2)
    if count1 > 1:
        score += fork_weight * (count1 - 1) // (3 if common1 else 1)
    if count2 > 1:
        score -= fork_weight * (count2 - 1) // (3 if common2 else 1)
    score += risk_weight * (risk2.bit_count() - risk1.bit_count())

    if style == 2:
        # Exact raw legal-move count, not safe mobility: a risky source may
        # still move if its destination repairs the revealed opposing line.
        for size in range(3):
            count = destinations[size].bit_count()
            score += count * (int(bool(reserve1[size])) + sources1[size].bit_count()
                              - int(bool(reserve2[size])) - sources2[size].bit_count())
    return score if player == 1 else -score


def balanced(state, player, view, lines, win_length):
    return _score(state, player, view, lines, win_length, 0)


def pressure(state, player, view, lines, win_length):
    return _score(state, player, view, lines, win_length, 1)


def mobility(state, player, view, lines, win_length):
    return _score(state, player, view, lines, win_length, 2)


def feasible_fast(state, player, view, lines, win_length):
    """Low-cost ablation: size-aware feasibility without fork/pin bookkeeping."""
    a, b, c, d, e, f, rs, rm, rl, os, om, ol = state
    one, two, destinations = view
    small1, medium1 = a & destinations[1], b & destinations[2]
    small2, medium2 = d & destinations[1], e & destinations[2]
    movement = constants.ALLOW_MOVES
    largest1 = (2 if rl or (movement and c) else
                1 if rm or (movement and medium1) else
                0 if rs or (movement and small1) else -1)
    largest2 = (2 if ol or (movement and f) else
                1 if om or (movement and medium2) else
                0 if os or (movement and small2) else -1)
    reachable1 = destinations[largest1] if largest1 >= 0 else 0
    reachable2 = destinations[largest2] if largest2 >= 0 else 0
    score = 14 * (one.bit_count() - two.bit_count())
    score += 6 * (medium1.bit_count() - medium2.bit_count())
    score += 16 * (c.bit_count() - f.bit_count())
    score += 2 * (rs - os) + 6 * (rm - om) + 13 * (rl - ol)
    score += 5 * ((one & ~reachable2).bit_count() - (two & ~reachable1).bit_count())
    weights = (0, 5, 32, 175, 2200) if win_length == 4 else (0, 12, 155, 2200)
    for line in lines:
        own1, own2 = one & line, two & line
        n1, n2 = own1.bit_count(), own2.bit_count()
        if not own2 & ~reachable1:
            score += weights[n1] // (1 + 2 * n2)
        if not own1 & ~reachable2:
            score -= weights[n2] // (1 + 2 * n1)
    return score if player == 1 else -score


EVALUATIONS = {
    "balanced": balanced,
    "pressure": pressure,
    "mobility": mobility,
    "feasible_fast": feasible_fast,
}
