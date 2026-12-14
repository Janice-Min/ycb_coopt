"""실험 1 (기구학 4변수 CMA-ES). run_opt.py --exp 1 과 같음 (예전 명령 호환).

    python run_exp1.py --layout sym    --seeds 0 1 2 3 4
    python run_exp1.py --layout nonsym --seeds 0 1 2 3 4
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run_opt import main  # noqa: E402

if __name__ == "__main__":
    main(exp_default=1)
