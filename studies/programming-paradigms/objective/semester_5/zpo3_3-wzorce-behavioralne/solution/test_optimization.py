import io, subprocess, sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOLUTION = HERE / 'optimization.py'
ORIGINAL = HERE.parent / 'optimization.py'


def run_solution():
    from optimization import TspProblem, KnapsackProblem
    buf = io.StringIO()
    with redirect_stdout(buf):
        for problem in (TspProblem(), KnapsackProblem()):
            problem.run()
    return buf.getvalue().strip()


def original_output():
    out = subprocess.run([sys.executable, str(ORIGINAL)], capture_output=True, text=True)
    return out.stdout.strip()


def test_abc_cannot_be_instantiated():
    from optimization import OptimizationProblem
    try:
        OptimizationProblem()
    except TypeError:
        return
    raise AssertionError('OptimizationProblem should be abstract')


def test_full_output_matches_original():
    assert run_solution() == original_output()


if __name__ == '__main__':
    test_abc_cannot_be_instantiated()
    test_full_output_matches_original()
    print('OK')
