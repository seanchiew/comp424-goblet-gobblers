"""Fay Xien workstream: submitted alpha-beta search, transpositions, and timing."""
import time
import unittest

import constants
from agents.student_agent import StudentAgent, _MATE, _SearchTimeout
from helpers import Move, check_move_validity, new_game


class SearchAndTimeTests(unittest.TestCase):
    def setUp(self):
        self.board, self.reserves, _, _ = new_game(31)
        self.agent = StudentAgent()
        self.agent._setup(self.board)
        self.state = self.agent._encode(self.board, self.reserves)
        self.view = self.agent._view(self.state)

    def test_deadline_check_rejects_expired_budget(self):
        self.agent.deadline = time.perf_counter() - 1
        with self.assertRaises(_SearchTimeout):
            self.agent._check_time()

    def test_relative_and_absolute_mate_scores_are_inverses(self):
        for score in (0, 42, _MATE - 3, -_MATE + 7):
            for ply in (0, 7, 99):
                with self.subTest(score=score, ply=ply):
                    saved = self.agent._relative_score(score, ply)
                    self.assertEqual(self.agent._absolute_score(saved, ply), score)

    def test_tt_key_ignores_ply_only_when_cap_is_distant(self):
        far1 = self.agent._tt_key(self.state, 1, 3, 12, 1)
        far2 = self.agent._tt_key(self.state, 1, 3, 13, 1)
        near1 = self.agent._tt_key(self.state, 1, 3, constants.MAX_PLIES - 2, 1)
        near2 = self.agent._tt_key(self.state, 1, 3, constants.MAX_PLIES - 1, 1)
        self.assertEqual(far1, far2)
        self.assertNotEqual(near1, near2)

    def test_search_value_agrees_with_and_without_transpositions(self):
        agent = self.agent
        agent.deadline = time.perf_counter() + 10.0
        agent.nodes = agent.generated = agent.leaves = 0
        agent.cutoffs = agent.tt_hits = agent.extensions = 0
        agent.use_tt = False
        no_cache = agent._search(self.state, 1, 1, -200000, 200000, 2, 0, self.view)
        agent.use_tt = True
        agent.tt.clear()
        with_cache = agent._search(self.state, 1, 1, -200000, 200000, 2, 0, self.view)
        self.assertEqual(no_cache, with_cache)

    def test_final_step_is_legal_in_either_seat(self):
        for player in (1, 2):
            with self.subTest(player=player):
                board, reserves, _, _ = new_game(player + 3)
                agent = StudentAgent()
                started = time.perf_counter()
                move = agent.step(board, reserves, player, 3 - player)
                elapsed = time.perf_counter() - started
                self.assertIsInstance(move, Move)
                self.assertTrue(check_move_validity(board, reserves, player, move))
                self.assertLess(elapsed, constants.STEP_TIME_LIMIT)


if __name__ == '__main__':
    unittest.main()
