"""Optimization problems solved with a Template Method.

ZPO 3.3 - behavioral design patterns exercise:
one template method orders the common steps, concrete problems
reimplement each step their own way.
"""

from abc import ABC, abstractmethod


class OptimizationProblem(ABC):
    """Template Method: the step order is common to every problem."""

    def run(self):
        data = self.get_data()
        solution = self.solve(data)
        self.show_solution(solution)

    @abstractmethod
    def get_data(self):
        """Provide the problem's input data."""

    @abstractmethod
    def solve(self, data):
        """Compute the solution from the data."""

    @abstractmethod
    def show_solution(self, solution):
        """Display the solution."""


class TspProblem(OptimizationProblem):
    """Travelling salesman problem solved with a greedy algorithm."""

    def get_data(self):
        d = [[999, 6, 1, 4], [3, 999, 5, 2], [7, 3, 999, 8], [6, 4, 9, 999]]
        return d

    def solve(self, d):
        n = len(d[0])
        route, route_length = [0], 0
        current_city = 0
        for _ in range(1, n):
            min_distance_from_current_city = min(d[current_city])
            next_city = d[current_city].index(min_distance_from_current_city)
            route_length += min_distance_from_current_city
            route.append(next_city)
            for i in range(n):
                d[i][current_city] = 999  # to forbid returning to the same city
            current_city = next_city
        return route, route_length

    def show_solution(self, solution):
        print('TSP: greedy algorithm produced route {} of length equal to {}'.format(solution[0], solution[1]))


class KnapsackProblem(OptimizationProblem):
    """Knapsack problem solved with a greedy algorithm."""

    def get_data(self):
        b, a, c = 10, [2, 5, 6, 5], [3, 9, 12, 8]
        return b, a, c

    def solve(self, d):
        from operator import itemgetter
        n = len(d[1])
        b, a, c = d
        profit, cost = 0, 0
        subset = []
        projects = [(i, c[i] / a[i]) for i in range(n)]
        projects = sorted(projects, key=itemgetter(1), reverse=True)
        for project in projects:
            if cost + a[project[0]] <= b:
                cost += a[project[0]]
                profit += c[project[0]]
                subset.append(project[0] + 1)
        return subset, profit

    def show_solution(self, solution):
        print('Knapsack: greedy algorithm produced: subset {} with profit equal to {}'.format(solution[0], solution[1]))


if __name__ == '__main__':
    for problem in (TspProblem(), KnapsackProblem()):
        problem.run()
