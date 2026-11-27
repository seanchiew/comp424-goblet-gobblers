"""Differential and tactical checks for the submitted agent.

Run from the project directory with Python 3.11:
    python -m unittest discover -s tests -v

The engine checks compare the private search representation with the supplied
rules, rather than assuming that an internally consistent search is correct.
"""

from contextlib import ExitStack, contextmanager
import random
import time
import unittest
from unittest.mock import patch

import numpy as np

import constants
from agents import student_agent
from helpers import (Move, check_endgame, check_move_validity, check_winner, execute_move,
                     get_valid_moves, new_game, top_view)


@contextmanager
def rules(allow_moves=True, win_length=4):
    """Change only this test process; restore every flag after each case."""
    with ExitStack() as stack:
        for module in (constants, student_agent):
            for name, value in (("ALLOW_MOVES", allow_moves),
                                ("WIN_LENGTH", win_length)):
                if hasattr(module, name):
                    stack.enter_context(patch.object(module, name, value))
        yield


def position(pieces=(), reserves=None):
    """Build a small tactical position, with an obstacle away from row zero."""
    board = np.zeros((4, 4, 3), dtype=np.int8)
    board[3, 3, :] = constants.OBSTACLE
    for row, col, size, owner in pieces:
        board[row, col, size] = owner
    supply = np.zeros((3, 3), dtype=np.int8)
    if reserves is not None:
        supply[1:] = reserves
    return board, supply


def api(agent, name, *args):
    """Allow pure conversion helpers to live at module or instance scope."""
    method = getattr(agent, name, None)
    if method is None:
        method = getattr(student_agent, name)
    return method(*args)


def prepared(board, reserves):
    agent = student_agent.StudentAgent()
    agent._setup(board)
    state = api(agent, "_encode", board, reserves)
    return agent, state, api(agent, "_view", state)


class EngineTests(unittest.TestCase):
    def assert_matches_helpers(self, board, reserves, agent):
        before_board, before_reserves = board.copy(), reserves.copy()
        state = api(agent, "_encode", board, reserves)
        view = api(agent, "_view", state)
        owners, sizes = top_view(board)

        expected_owners = tuple(
            sum(1 << (4 * r + c) for r in range(4) for c in range(4)
                if owners[r, c] == player)
            for player in (1, 2)
        )
        expected_destinations = tuple(
            sum(1 << (4 * r + c) for r in range(4) for c in range(4)
                if owners[r, c] != constants.OBSTACLE and sizes[r, c] < size)
            for size in range(3)
        )
        self.assertEqual(tuple(view[:2]), expected_owners)
        self.assertEqual(tuple(view[2]), expected_destinations)

        for player in (1, 2):
            with self.subTest(player=player):
                generated = api(agent, "_moves", state, player, view)
                decoded = [api(agent, "_decode", move) for move in generated]
                official = get_valid_moves(board, reserves, player)
                self.assertEqual(len(decoded), len(set(decoded)), "duplicate moves")
                self.assertEqual(set(decoded), set(official))
                winning_moves = set()

                for encoded, move in zip(generated, decoded):
                    expected_board, expected_reserves = board.copy(), reserves.copy()
                    execute_move(expected_board, expected_reserves, player, move)
                    child = api(agent, "_play", state, player, encoded)
                    self.assertEqual(
                        child, api(agent, "_encode", expected_board, expected_reserves),
                        f"transition differs for {move}",
                    )
                    winner = check_winner(expected_board, player)
                    self.assertEqual(
                        api(agent, "_winner", api(agent, "_view", child), player),
                        winner, f"winner differs after {move}",
                    )
                    if winner == player:
                        winning_moves.add(move)

                immediate = api(agent, "_winning_move", state, player, view)
                self.assertEqual(immediate is not None, bool(winning_moves))
                if immediate is not None:
                    self.assertIn(api(agent, "_decode", immediate), winning_moves)

        self.assertEqual(state, api(agent, "_encode", board, reserves))
        np.testing.assert_array_equal(board, before_board)
        np.testing.assert_array_equal(reserves, before_reserves)

    def test_random_reachable_states_under_all_rule_settings(self):
        for allow_moves in (False, True):
            for win_length in (3, 4):
                with rules(allow_moves, win_length):
                    for seed in (3, 17, 42):
                        rng = random.Random(seed)
                        board, reserves, _, _ = new_game(seed)
                        agent = student_agent.StudentAgent()
                        agent._setup(board)
                        for ply in range(16):
                            with self.subTest(allow_moves=allow_moves,
                                              win_length=win_length,
                                              seed=seed, ply=ply):
                                self.assert_matches_helpers(board, reserves, agent)
                            player = 1 + ply % 2
                            moves = get_valid_moves(board, reserves, player)
                            if not moves:
                                if allow_moves or not get_valid_moves(
                                        board, reserves, 3 - player):
                                    break
                                continue
                            execute_move(board, reserves, player, rng.choice(moves))
                            if check_winner(board, player):
                                break

    def test_opponent_line_wins_when_both_lines_are_completed(self):
        board, reserves = position([
            (0, 0, 0, 1), (0, 1, 1, 1), (0, 2, 2, 1),
            (1, 0, 0, 2), (1, 1, 1, 2), (1, 2, 2, 2),
            (1, 3, 0, 2), (1, 3, 1, 1),
        ])
        with rules():
            agent, state, view = prepared(board, reserves)
            move = Move((1, 3), (0, 3), 1)
            encoded = next(m for m in api(agent, "_moves", state, 1, view)
                           if api(agent, "_decode", m) == move)
            child = api(agent, "_play", state, 1, encoded)
            self.assertEqual(api(agent, "_winner", api(agent, "_view", child), 1), 2)
            self.assertIsNone(api(agent, "_winning_move", state, 1, view))
            self.assert_matches_helpers(board, reserves, agent)

    def test_destination_can_cover_the_line_revealed_at_source(self):
        board, reserves = position([
            (1, 0, 0, 2), (1, 1, 1, 2), (1, 2, 1, 2),
            (1, 3, 0, 2), (1, 3, 2, 1),
        ])
        with rules():
            agent, state, view = prepared(board, reserves)
            move = Move((1, 3), (1, 1), 2)
            encoded = next(m for m in api(agent, "_moves", state, 1, view)
                           if api(agent, "_decode", m) == move)
            child = api(agent, "_play", state, 1, encoded)
            self.assertEqual(api(agent, "_winner", api(agent, "_view", child), 1), 0)
            self.assert_matches_helpers(board, reserves, agent)

    def test_winning_move_can_reveal_own_piece_in_same_line(self):
        with rules():
            for buried_owner in (1, 2):
                board, reserves = position([
                    (0, 0, 0, 1), (0, 1, 1, 1),
                    (0, 2, 0, buried_owner), (0, 2, 2, 1),
                ])
                agent, state, view = prepared(board, reserves)
                immediate = api(agent, "_winning_move", state, 1, view)
                if buried_owner == 1:
                    self.assertIsNotNone(immediate)
                    self.assertEqual(api(agent, "_decode", immediate),
                                     Move((0, 2), (0, 3), 2))
                else:
                    self.assertIsNone(immediate)
                self.assert_matches_helpers(board, reserves, agent)

    def test_self_cover_and_movement_with_reserves_remain_legal(self):
        board, reserves = position([
            (0, 0, 0, 1), (1, 1, 2, 1), (2, 2, 1, 2),
        ], reserves=((1, 1, 1), (1, 1, 1)))
        with rules():
            agent, state, view = prepared(board, reserves)
            moves = {api(agent, "_decode", m)
                     for m in api(agent, "_moves", state, 1, view)}
            self.assertIn(Move(None, (0, 0), 1), moves)
            self.assertIn(Move((1, 1), (0, 0), 2), moves)
            self.assert_matches_helpers(board, reserves, agent)


class SearchTests(unittest.TestCase):
    def value(self, board, reserves, player, ply=10):
        agent, state, view = prepared(board, reserves)
        agent.deadline = time.perf_counter() + 5.0
        agent.nodes = agent.generated = agent.leaves = 0
        agent.cutoffs = agent.tt_hits = agent.extensions = 0
        # An exhausted quiescence budget must not suppress a real terminal
        # position or a mandatory pass. The horizon itself is already reached.
        return agent._search(state, player, 0, -200000, 200000, ply, 0, view)

    def test_no_moves_are_handled_before_horizon_evaluation(self):
        with rules(allow_moves=False):
            board, reserves = position([(0, 0, 0, 1)])
            for player in (1, 2):
                self.assertEqual(self.value(board, reserves, player), 0)

            # P1 passes, then P2 completes the top row on the following ply.
            board, reserves = position([
                (0, 0, 0, 2), (0, 1, 1, 2), (0, 2, 2, 2),
            ])
            reserves[2, 0] = 1
            self.assertEqual(self.value(board, reserves, 1),
                             12 - student_agent._MATE)

        with rules(allow_moves=True):
            board, reserves = position([(0, 0, 0, 2)])
            self.assertEqual(self.value(board, reserves, 1),
                             10 - student_agent._MATE)

    def test_line_has_priority_over_ply_cap(self):
        with rules():
            board, reserves = position([
                (0, 0, 0, 1), (0, 1, 1, 1), (0, 2, 2, 1), (0, 3, 0, 1),
            ])
            self.assertEqual(self.value(board, reserves, 2, constants.MAX_PLIES),
                             constants.MAX_PLIES - student_agent._MATE)
            board[0, 3, 0] = 0
            reserves[1, 0] = 1
            self.assertEqual(self.value(board, reserves, 1, constants.MAX_PLIES), 0)

    def reference_minimax(self, board, reserves, player, depth, ply, agent):
        """Unpruned oracle using the supplied rules for every tree operation."""
        over, winner, _ = check_endgame(board, reserves, player, ply)
        if over:
            if winner == 0:
                return 0
            return (student_agent._MATE - ply if winner == player
                    else ply - student_agent._MATE)
        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return -self.reference_minimax(board, reserves, 3 - player,
                                           depth - 1, ply + 1, agent)

        owners, _ = top_view(board)
        # A move can add at most one visible square to the mover's colour.
        # This inexpensive necessary condition avoids pointless child copies
        # at early-game leaves, without sharing the search's tactical code.
        can_win_now = int(np.count_nonzero(owners == player)) >= constants.WIN_LENGTH - 1
        children = []
        if depth > 0 or can_win_now:
            for move in moves:
                child_board, child_reserves = board.copy(), reserves.copy()
                execute_move(child_board, child_reserves, player, move)
                if can_win_now and check_winner(child_board, player) == player:
                    return student_agent._MATE - ply - 1
                if depth > 0:
                    children.append((child_board, child_reserves))
        if depth <= 0:
            state = agent._encode(board, reserves)
            return agent._evaluate(state, player, agent._view(state))
        return max(-self.reference_minimax(child_board, child_reserves,
                                           3 - player, depth - 1, ply + 1, agent)
                   for child_board, child_reserves in children)

    def test_alpha_beta_and_transpositions_match_unpruned_minimax(self):
        with rules():
            for seed, prefix in ((3, 0), (17, 1), (42, 2), (8, 3)):
                board, reserves, _, _ = new_game(seed)
                rng = random.Random(seed)
                for ply in range(prefix):
                    player = 1 + ply % 2
                    move = rng.choice(get_valid_moves(board, reserves, player))
                    execute_move(board, reserves, player, move)
                player = 1 + prefix % 2
                agent, state, view = prepared(board, reserves)
                expected = self.reference_minimax(board, reserves, player, 2, prefix, agent)
                agent.deadline = time.perf_counter() + 30.0
                agent.nodes = agent.generated = agent.leaves = 0
                agent.cutoffs = agent.tt_hits = agent.extensions = 0
                with self.subTest(seed=seed, prefix=prefix):
                    agent.use_tt = False
                    value = agent._search(state, player, 2, -200000, 200000,
                                          prefix, 0, view)
                    self.assertEqual(value, expected)

                    agent.use_tt = True
                    agent.tt.clear()
                    # Seed lower and upper bounds through genuinely narrower
                    # searches, then demand an exact full-window answer using
                    # the same table. No synthetic cache entries are injected.
                    lower = agent._search(state, player, 2, expected - 30,
                                          expected - 1, prefix, 0, view)
                    self.assertGreaterEqual(lower, expected - 1)
                    self.assertLessEqual(lower, expected)
                    upper = agent._search(state, player, 2, expected + 1,
                                          expected + 30, prefix, 0, view)
                    self.assertLessEqual(upper, expected + 1)
                    self.assertGreaterEqual(upper, expected)
                    value = agent._search(state, player, 2, -200000, 200000,
                                          prefix, 0, view)
                    self.assertEqual(value, expected)
                    self.assertGreater(agent.tt_hits, 0)

    def test_repeated_position_is_not_automatically_a_draw(self):
        with rules():
            board, reserves = position([
                (0, 0, 2, 1), (1, 1, 0, 1), (2, 2, 2, 2),
            ])
            original_board, original_reserves = board.copy(), reserves.copy()
            for player, move in (
                (1, Move((0, 0), (0, 1), 2)),
                (2, Move((2, 2), (2, 1), 2)),
                (1, Move((0, 1), (0, 0), 2)),
                (2, Move((2, 1), (2, 2), 2)),
            ):
                execute_move(board, reserves, player, move)
            np.testing.assert_array_equal(board, original_board)
            np.testing.assert_array_equal(reserves, original_reserves)
            self.assertFalse(check_endgame(board, reserves, 1, 14)[0])
            before = self.value(original_board, original_reserves, 1, 10)
            after = self.value(board, reserves, 1, 14)
            self.assertNotEqual(before, 0)
            self.assertEqual(after, before)


class StepTests(unittest.TestCase):
    def checked_step(self, board, reserves, player):
        before_board, before_reserves = board.copy(), reserves.copy()
        agent = student_agent.StudentAgent()
        start = time.perf_counter()
        move = agent.step(board, reserves, player, 3 - player)
        elapsed = time.perf_counter() - start
        self.assertIsInstance(move, Move)
        self.assertTrue(check_move_validity(board, reserves, player, move))
        self.assertLess(elapsed, constants.STEP_TIME_LIMIT)
        np.testing.assert_array_equal(board, before_board)
        np.testing.assert_array_equal(reserves, before_reserves)
        return move

    def test_takes_immediate_win_in_either_seat(self):
        with rules():
            for player in (1, 2):
                board, reserves = position([
                    (0, 0, 0, player), (0, 1, 1, player), (0, 2, 2, player),
                ])
                reserves[player, 0] = 1
                move = self.checked_step(board, reserves, player)
                execute_move(board, reserves, player, move)
                self.assertEqual(check_winner(board, player), player)

    def test_blocks_only_immediate_threat_in_either_seat(self):
        with rules():
            for player in (1, 2):
                opponent = 3 - player
                board, reserves = position([
                    (0, 0, 0, opponent), (0, 1, 1, opponent),
                    (0, 2, 2, opponent),
                ])
                reserves[player, 0] = 1
                reserves[opponent, 0] = 1
                move = self.checked_step(board, reserves, player)
                self.assertEqual(move, Move(None, (0, 3), 0))
                execute_move(board, reserves, player, move)
                for reply in get_valid_moves(board, reserves, opponent):
                    child_board, child_reserves = board.copy(), reserves.copy()
                    execute_move(child_board, child_reserves, opponent, reply)
                    self.assertNotEqual(check_winner(child_board, opponent), opponent)


if __name__ == "__main__":
    unittest.main()
