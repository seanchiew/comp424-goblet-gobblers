import unittest
import time

import numpy as np

import constants
from agents.student_agent import StudentAgent
from helpers import Move, check_winner, execute_move, get_valid_moves, new_game


class StateAndTacticsTests(unittest.TestCase):
    @staticmethod
    def prepared(board, reserves):
        agent = StudentAgent()
        agent._setup(board)
        state = agent._encode(board, reserves)
        return agent, state, agent._view(state)

    def test_move_generator_matches_official_rules(self):
        for seed in (1, 17, 42):
            board, reserves, _, _ = new_game(seed)
            agent, state, view = self.prepared(board, reserves)
            for player in (1, 2):
                with self.subTest(seed=seed, player=player):
                    ours = [agent._decode(m) for m in agent._moves(state, player, view)]
                    self.assertEqual(len(ours), len(set(ours)))
                    self.assertEqual(set(ours), set(get_valid_moves(board, reserves, player)))

    def test_encoded_move_transition_matches_official_engine(self):
        board, reserves, _, _ = new_game(15)
        agent, state, view = self.prepared(board, reserves)
        for move in agent._moves(state, 1, view):
            b, r = board.copy(), reserves.copy()
            execute_move(b, r, 1, agent._decode(move))
            self.assertEqual(agent._play(state, 1, move), agent._encode(b, r))

    def test_opponent_first_winner_priority_after_uncovering(self):
        board = np.zeros((4, 4, 3), dtype=np.int8)
        board[3, 3, :] = constants.OBSTACLE
        for row, col, size, owner in (
            (0, 0, 0, 1), (0, 1, 1, 1), (0, 2, 2, 1),
            (1, 0, 0, 2), (1, 1, 1, 2), (1, 2, 2, 2),
            (1, 3, 0, 2), (1, 3, 1, 1),
        ):
            board[row, col, size] = owner
        reserves = np.zeros((3, 3), dtype=np.int8)
        agent, state, view = self.prepared(board, reserves)
        target = Move((1, 3), (0, 3), 1)
        code = next(m for m in agent._moves(state, 1, view) if agent._decode(m) == target)
        child = agent._play(state, 1, code)
        self.assertEqual(agent._winner(agent._view(child), 1), 2)
        b, r = board.copy(), reserves.copy()
        execute_move(b, r, 1, target)
        self.assertEqual(check_winner(b, 1), 2)

    def test_immediate_win_detection(self):
        board = np.zeros((4, 4, 3), dtype=np.int8)
        board[3, 3, :] = constants.OBSTACLE
        board[0, 0, 0] = board[0, 1, 0] = board[0, 2, 0] = 1
        reserves = np.zeros((3, 3), dtype=np.int8)
        reserves[1, 0] = 1
        agent, state, view = self.prepared(board, reserves)
        code = agent._winning_move(state, 1, view)
        self.assertIsNotNone(code)
        self.assertEqual(agent._decode(code), Move(None, (0, 3), 0))

    def test_fork_checker_accepts_already_terminal_win(self):
        board = np.zeros((4, 4, 3), dtype=np.int8)
        board[3, 3, :] = constants.OBSTACLE
        board[0, :, 0] = 1
        reserves = np.zeros((3, 3), dtype=np.int8)
        agent, state, view = self.prepared(board, reserves)
        agent.deadline = time.perf_counter() + 5
        self.assertTrue(agent._forced_fork(state, 1, view, 4))


    def test_true_and_false_fork_examples(self):
        # Two original V2 tactical fixtures, now exercising the submitted agent.
        examples = (
            (((0, 0, 2, 1), (0, 1, 1, 1), (0, 2, 1, 1),
              (1, 0, 0, 1), (2, 0, 0, 1)), ((1, 1, 0), (1, 1, 1)), True),
            (((0, 0, 0, 1), (0, 1, 2, 1), (0, 2, 1, 1),
              (1, 0, 1, 1), (2, 0, 2, 1)), ((1, 1, 1), (0, 1, 0)), False),
        )
        for pieces, supplies, expected in examples:
            with self.subTest(expected=expected):
                board = np.zeros((4, 4, 3), dtype=np.int8)
                board[3, 3, :] = constants.OBSTACLE
                for row, col, size, owner in pieces:
                    board[row, col, size] = owner
                reserves = np.zeros((3, 3), dtype=np.int8)
                reserves[1:] = supplies
                agent, state, view = self.prepared(board, reserves)
                agent.deadline = time.perf_counter() + 5
                self.assertEqual(agent._forced_fork(state, 1, view, 12), expected)


if __name__ == '__main__':
    unittest.main()
