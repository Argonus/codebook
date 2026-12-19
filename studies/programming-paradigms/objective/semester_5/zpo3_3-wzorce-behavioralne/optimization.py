
def tsp_get_data():
    d = [[999, 6, 1, 4], [3, 999, 5, 2], [7, 3, 999, 8], [6, 4, 9, 999]]
    return d


def tsp_solve(d):
    n = len(d[0])
    route, route_length = [0], 0
    current_city = 0
    for i in range(1, n):
        min_distance_from_current_city = min(d[current_city])
        next_city = d[current_city].index(min_distance_from_current_city)
        route_length += min_distance_from_current_city
        route.append(next_city)
        for i in range(n):
            d[i][current_city] = 999  # to forbid returning to the same city
        current_city = next_city
    return route, route_length


def tsp_show_solution(s):
    print('TSP: greedy algorithm produced route {} of length equal to {}'.format(s[0], s[1]))


def knapsack_get_data():
    a = [2, 5, 6, 5]
    c = [3, 9, 12, 8]
    b = 10
    return b, a, c


def knapsack_solve(d):
        from operator import itemgetter
        n = len(d[1])
        b, a, c = d[0], d[1], d[2]
        profit, cost = 0, 0
        subset = []
        lista = [(i, c[i] / a[i]) for i in range(n)]
        lista = sorted(lista, key=itemgetter(1), reverse=True)
        for elem in lista:
            if cost + a[elem[0]] <= b:
                cost += a[elem[0]]
                profit += c[elem[0]]
                subset.append(elem[0] + 1)
        return subset, profit,


def knapsack_show_solution(s):
    print('Knapsack: greedy algorithm produced: subset {} with profit equal to {}'.format(s[0], s[1]))


d = tsp_get_data()
s = tsp_solve(d)
tsp_show_solution(s)

d = knapsack_get_data()
s = knapsack_solve(d)
knapsack_show_solution(s)
