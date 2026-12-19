# ZPO 3.3 — Wzorce behawioralne: projekt rozwiązania

Status: **zatwierdzony** (2019-12-19, w rozmowie z Piotrem)

## Cel

Refaktoryzacja `optimization.py` zgodnie z poleceniem: struktura programu,

- umożliwiająca łatwe dodawanie kolejnych typów problemów optymalizacyjnych,
- pozwalająca różnicować sposób pobierania danych, algorytm i prezentację wyników,
- wydzielająca część wspólną dla wszystkich problemów.

## Podejścia rozważone

| Wariant | Opis | Trade-off | Decyzja |
|---------|------|-----------|---------|
| A: Template Method | Abstrakcyjna klasa bazowa z metodą szablonową `run()`, 2 podklasy | Minimalny UML, dokładnie pod podpowiedź („wzorzec, który porządkuje algorytm") | **wybrany** |
| B: Template Method + Strategy | Krok `solve()` jako obiekt-strategia wstrzykiwany konstruktorem | Dwa wzorce tam, gdzie treść mówi „lub"; więcej klas | odrzucony |

## Decyzje projektowe

- **Wzorzec: Template Method** (metoda szablonowa). Wspólne kroki, różnie realizowane → metoda szablonowa porządkuje algorytm, a abstrakcyjne podstawowe operacje pozwalają każdemu problemowi je różnicować.
- `OptimizationProblem` (ABC, `abc.ABC`):
  - `run()` — **metoda szablonowa** o zamkniętej sekwencji: `data = self.get_data(); s = self.solve(data); self.show_solution(s)`,
  - `get_data()`, `solve(data)`, `show_solution(solution)` — metody abstrakcyjne.
- Kroki komunikują się przez parametry (`d` → `s`) — najbliżej oryginalnych funkcji `*_get_data` / `*_solve` / `*_show_solution`; `get_data()` zwraca świeże struktury przy każdym wywołaniu (algorytmy mutują dane wejściowe).
- Klasy konkretne: `TspProblem`, `KnapsackProblem` — te same algorytmy zachłanne przepisane 1:1 z oryginału (te same komunikaty wyjściowe).
- Sterownik: `for problem in (TspProblem(), KnapsackProblem()): problem.run()`.
- Nowy problem w przyszłości = nowy podklasa z trzema krokami; `run()` bez zmian (OCP).

## UML (skic)

```mermaid
classDiagram
    class OptimizationProblem {
        <<abstract>>
        +run() void
        +get_data()* d
        +solve(d)* s
        +show_solution(s)* void
    }
    class TspProblem {
        +get_data() d
        +solve(d) s
        +show_solution(s) void
    }
    class KnapsackProblem {
        +get_data() d
        +solve(d) s
        +show_solution(s) void
    }
    OptimizationProblem <|-- TspProblem
    OptimizationProblem <|-- KnapsackProblem
```

## Non-goals

- Podmienialne algorytmy w trakcie działania (wzorzec Strategy) — świadomie nie w tym wariantach.
- Ładowanie danych z plików/API, CLI.
- Framework testowy (pytest) — weryfikacja porównaniem wyjścia z oryginałem.

## Kryterium poprawności

Wyjście `solution/optimization.py` identyczne z wyjściem `optimization.py`:

```
TSP: greedy algorithm produced route [0, 2, 1, 3] of length equal to 6
Knapsack: greedy algorithm produced: subset [3, 1] with profit equal to 15
```

## Rezultaty (polecenie)

1. Diagram UML → README (Mermaid),
2. uzasadnienie wzorca → README,
3. zmodyfikowany kod → `solution/optimization.py` (oryginał zostaje nietknięty jako referencja).
