import unittest

from agents.student_agent import StudentAgent, EVALUATIONS
from helpers import execute_move, get_valid_moves, new_game


class EvaluationAndOrderingTests(unittest.TestCase):
    def setUp(self):
        board, reserves, _, _ = new_game(23)
        # Exercise a position with both colours and nonempty reserves.
        for player in (1, 2, 1, 2):
            moves = get_valid_moves(board, reserves, player)
            execute_move(board, reserves, player, moves[min(4, len(moves) - 1)])
        self.agent = StudentAgent()
        self.agent._setup(board)
        self.state = self.agent._encode(board, reserves)
        self.view = self.agent._view(self.state)

    def test_evaluation_antisymmetric_between_seats(self):
        for style in EVALUATIONS:
            with self.subTest(style=style):
                self.agent.eval_style = style
                self.assertEqual(self.agent._static_evaluate(self.state, 1, self.view),
                                 -self.agent._static_evaluate(self.state, 2, self.view))

    def test_eval_cache_returns_same_value_and_records_hit(self):
        agent = self.agent
        first = agent._evaluate(self.state, 1, self.view)
        size = len(agent.eval_cache)
        second = agent._evaluate(self.state, 1, self.view)
        self.assertEqual(first, second)
        self.assertEqual(size, len(agent.eval_cache))
        self.assertGreaterEqual(agent.eval_cache_hits, 1)
        self.assertEqual(agent._evaluate(self.state, 2, self.view), -first)

    def test_move_ordering_preserves_all_legal_codes(self):
        agent, state, view = self.agent, self.state, self.view
        legal = agent._moves(state, 1, view)
        preferred = legal[-1]
        agent.generated = 0
        ordered = list(agent._move_order(state, 1, view, preferred, 0))
        self.assertEqual(len(ordered), len(set(ordered)))
        self.assertEqual(set(ordered), set(legal))
        self.assertEqual(ordered[0], preferred)

    def test_ordered_children_scores_descending(self):
        agent, state, view = self.agent, self.state, self.view
        agent.generated = 0
        children = agent._ordered(state, 1, view, None)
        self.assertEqual(len(children), len(agent._moves(state, 1, view)))
        self.assertEqual([x[0] for x in children], sorted((x[0] for x in children), reverse=True))


if __name__ == '__main__':
    unittest.main()
