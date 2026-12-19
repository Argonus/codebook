# ZPO 3.3 Template Method Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor `optimization.py` into a Template Method structure (`solution/optimization.py`), producing output identical to the original, plus README documentation (UML + pattern justification).

**Architecture:** Abstract base class `OptimizationProblem` with template method `run()` fixing the sequence `get_data() → solve(data) → show_solution(solution)`; three abstract step methods. Concrete subclasses `TspProblem` and `KnapsackProblem` reimplement the original greedy algorithms verbatim.

**Tech Stack:** Python 3, stdlib only (`abc`), no external dependencies.

**Spec:** `studies/programming-paradigms/objective/semester_5/zpo3_3-wzorce-behavioralne/design.md` (approved)

## Global Constraints

- Python 3 standard library only — no pip installs.
- Output messages byte-identical to the original file (exact strings pinned in tests).
- The original `optimization.py` in the task folder must never be modified.
- Step names mirror the original: `get_data`, `solve`, `show_solution`.
- Run and test from repo root or task folder with `python3`.

## Review Focus

- Refactor must not silently change messages, numbering, or result values → identical-output test covers it (Task 2).
- `solve` mutates its input (TSP replaces columns with 999); steps must communicate via parameters, and `get_data` must build returns fresh → sequential full-output test covers it (Task 2).
- Knapsack subset numbering is 1-indexed (original uses `elem[0] + 1`) → exact expected line asserted (Task 2).
- Instantiating the abstract base must fail (it is the pattern's contract) → assertion in test file (Task 1).
- README Mermaid must be a fenced ` ```mermaid ` code block for GitHub rendering → grep check (Task 3).

---

### Task 1: Template Method base + `TspProblem`

**Files:**
- Create: `studies/programming-paradigms/objective/semester_5/zpo3_3-wzorce-behavioralne/solution/optimization.py`
- Create: `studies/programming-paradigms/objective/semester_5/zpo3_3-wzorce-behavioralne/solution/test_optimization.py`

**Interfaces:**
- Consumes: original greedy TSP logic and message string from `optimization.py` (`tsp_get_data`, `tsp_solve`, `tsp_show_solution`).
- Produces: `OptimizationProblem(ABC)` — `run()` template, abstract `get_data() -> d`, `solve(data) -> s`, `show_solution(solution) -> None`; `TspProblem(OptimizationProblem)` — `get_data` returns distance matrix, `solve(d)` returns `(route, route_length)`, `show_solution(s)` prints the TSP message. Driver block in `if __name__ == '__main__':` runs `(TspProblem(),)`.

- [ ] **Step 1: Write the failing test** — `solution/test_optimization.py`, runnable by plain `python3` (no pytest):

```python
import io, subprocess, sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOLUTION = HERE / 'optimization.py'
ORIGINAL = HERE.parent / 'optimization.py'


def run_solution():
    from optimization import TspProblem, OptimizationProblem  # noqa: F401
    buf = io.StringIO()
    with redirect_stdout(buf):
        TspProblem().run()
    return buf.getvalue().strip()


def original_output():
    out = subprocess.run([sys.executable, str(ORIGINAL)], capture_output=True, text=True)
    return out.stdout.strip().splitlines()[0]


def test_abc_cannot_be_instantiated():
    from optimization import OptimizationProblem
    try:
        OptimizationProblem()
    except TypeError:
        return
    raise AssertionError('OptimizationProblem should be abstract')


def test_tsp_line_matches_original():
    assert run_solution() == original_output()


if __name__ == '__main__':
    test_abc_cannot_be_instantiated()
    test_tsp_line_matches_original()
    print('OK')
```

- [ ] **Step 2: Run test to verify it fails** — `cd studies/programming-paradigms/objective/semester_5/zpo3_3-wzorce-behavioralne/solution && python3 test_optimization.py` → Expected: `ModuleNotFoundError: No module named 'optimization'`.

- [ ] **Step 3: Implement the ABC, `TspProblem`, driver** in `solution/optimization.py`. Template method calls the three steps in order; TSP steps are the original greedy logic (nearest unvisited city; forbid revisits by rewriting the column to 999) and the original message. Driver runs only `TspProblem` for now.

- [ ] **Step 4: Run test to verify it passes** — same command → Expected: prints `OK`.

- [ ] **Step 5: Commit** — `git add solution/ && git commit -m "ZPO 3.3: Template Method base + TSP"`.

### Task 2: `KnapsackProblem` + full driver

**Files:**
- Modify: `studies/programming-paradigms/objective/semester_5/zpo3_3-wzorce-behavioralne/solution/optimization.py`
- Modify: `studies/programming-paradigms/objective/semester_5/zpo3_3-wzorce-behavioralne/solution/test_optimization.py`

**Interfaces:**
- Consumes: `OptimizationProblem`, `TspProblem`, `run_solution` from Task 1; original knapsack logic (`knapsack_get_data`, `knapsack_solve`, `knapsack_show_solution`).
- Produces: `KnapsackProblem(OptimizationProblem)` — `get_data()` returns `(budget, costs, profits) = (10, [2, 5, 6, 5], [3, 9, 12, 8])`, `solve(d)` returns `(subset_1indexed, profit)`, `show_solution(s)` prints the Knapsack message. Driver runs `(TspProblem(), KnapsackProblem())`.

- [ ] **Step 1: Extend the failing test** — strengthen `run_solution` to run every registered problem (driver-equivalent), add test asserting the full two-line output equals the original's full output:

```python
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
```

Test name: `test_full_output_matches_original` (replaces `test_tsp_line_matches_original` body usage; keep the ABC test).

- [ ] **Step 2: Run test to verify it fails** — same command → Expected: `NameError: name 'KnapsackProblem' is not defined`.

- [ ] **Step 3: Implement `KnapsackProblem` and extend the driver** — greedy knapsack: sort projects 1-indexed by profit/cost descending, pack while the budget allows; message identical to the original. Driver becomes `for problem in (TspProblem(), KnapsackProblem()): problem.run()`.

- [ ] **Step 4: Run test to verify it passes** — same command → Expected: prints `OK`.

- [ ] **Step 5: Commit** — `git add solution/ && git commit -m "ZPO 3.3: KnapsackProblem, full driver, identical-output test"`.

### Task 3: README solution section (UML + justification)

**Files:**
- Modify: `studies/programming-paradigms/objective/semester_5/zpo3_3-wzorce-behavioralne/README.md`

**Interfaces:**
- Consumes: final class structure from Task 2; UML sketch and justification text from `design.md`.
- Produces: README section **„Rozwiązanie"** with: (1) Mermaid class diagram as approved in `design.md`, (2) „Jaki wzorzec i dlaczego" subsection — Template Method, because the three steps are common but differently realized (matches the task hint), abstract steps let each problem differ, adding a problem means adding a subclass without touching `run()`, (3) how-to-run: `python3 solution/optimization.py` (from the `solution/` directory).

- [ ] **Step 1: Append the section** to README.md, reusing the Mermaid block and the arguments from `design.md`.

- [ ] **Step 2: Verify** — `grep -c '```mermaid' README.md` → Expected: `1`; and `python3 solution/optimization.py` prints the two expected lines.

- [ ] **Step 3: Commit** — `git add README.md && git commit -m "ZPO 3.3: README solution docs (UML + justification)"`.

## Self-review

- Spec coverage: polecenie item 1 → Task 3 (UML), item 2 → Task 3 (justification), item 3 → Tasks 1–2 (code); kryterium poprawności → identical-output test; non-goals respected (no Strategy, no file I/O, no pytest).
- Each step is a single unambiguous action; only `solve` bodies are open (signatures + original logic + test fix values).
- Interfaces consistent: `run_solution` used by Task 1 test, redefined in Task 2 with the same purpose; class/method names identical everywhere.
- Review Focus lines each map to a test or verification step in their owning task.
- Plan length is proportionate to a ~100-line deliverable.
