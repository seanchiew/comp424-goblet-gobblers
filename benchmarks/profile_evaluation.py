"""Development-only microbenchmark of final agent evaluation caching.

Run: python benchmarks/profile_evaluation.py
This does not measure tournament strength or require external data.
"""
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.student_agent import StudentAgent
from helpers import new_game


def main():
    board, reserves, _, _ = new_game(23)
    agent = StudentAgent()
    agent._setup(board)
    state = agent._encode(board, reserves)
    view = agent._view(state)
    trials = 2000
    agent.use_eval_cache = False
    begin = perf_counter()
    for _ in range(trials):
        agent._evaluate(state, 1, view)
    uncached = perf_counter() - begin
    agent.use_eval_cache = True
    agent.eval_cache.clear()
    begin = perf_counter()
    for _ in range(trials):
        agent._evaluate(state, 1, view)
    cached = perf_counter() - begin
    print(f'{trials} repeated evaluations, uncached={uncached:.6f}s, cached={cached:.6f}s')
    print(f'cache hits={agent.eval_cache_hits}; repeated-state microbenchmark only')


if __name__ == '__main__':
    main()
