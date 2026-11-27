"""Run paired-seat strict baseline matches using the provided simulator.

Examples:
  python benchmarks/paired_baselines.py --opponent random_agent --games 4
  python benchmarks/paired_baselines.py --opponent greedy_agent --games 4

Development-only script; NOT imported by student_agent.py.
"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opponent', choices=['random_agent', 'greedy_agent'], default='random_agent')
    parser.add_argument('--games', type=int, default=4, help='Even number to swap seats')
    args = parser.parse_args()
    if args.games < 2 or args.games % 2:
        parser.error('--games must be an even integer >= 2')
    command = [sys.executable, 'simulator.py', '--player_1', 'student_agent',
               '--player_2', args.opponent, '--autoplay', '--autoplay_runs',
               str(args.games), '--strict']
    print(' '.join(command), flush=True)
    completed = subprocess.run(command, cwd=ROOT, check=False)
    raise SystemExit(completed.returncode)


if __name__ == '__main__':
    main()
