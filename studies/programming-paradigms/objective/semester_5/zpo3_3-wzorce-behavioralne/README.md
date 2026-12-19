# Wzorce behawioralne — zadanie (ZPO 3.3)

Zadanie projektowe: zaprojektowanie struktury systemu do rozwiązywania problemów
optymalizacyjnych, w którym każdy problem przechodzi przez trzy wspólne kroki
realizowane różnie w zależności od rodzaju problemu:

1. pobieranie lub generowanie danych,
2. rozwiązywanie problemu,
3. wyświetlanie rozwiązania.

Na obecnym etapie system obsługuje dwa typy problemów (oba rozwiązywane
algorytmami zachłannymi):

- **problem komiwojażera** — dane: macierz odległości `d` między miastami,
- **problem plecakowy** — dane: budżet `b`, nakłady `a`, zyski `c`.

## Polecenie

Zaprojektować strukturę programu tak, aby:

- umożliwiała w przyszłości łatwe dodawanie kolejnych typów problemów optymalizacyjnych,
- pozwalała różnicować sposób pobierania danych, algorytm i prezentację wyników,
- jednocześnie wydzielała część wspólną dla wszystkich problemów.

W rozwiązaniu należy:

1. naszkicować proponowaną strukturę w postaci diagramu UML,
2. określić, jaki wzorzec projektowy został zastosowany i dlaczego,
3. odpowiednio zmodyfikować dostarczony kod.

Podpowiedź z treści zadania: wspólny proces (trzy kroki, ale różnie realizowane)
naturalnie prowadzi do wzorca porządkującego algorytm lub pozwalającego wymieniać
jego elementy → **Template Method** (metoda szablonowa).

## Pliki

- `zpo3_3 zad wzorce behawioralne.pdf` — treść zadania z przykładami danych i rozwiązań,
- `optimization.py` — kod startowy (proceduralne rozwiązania TSP i knapsack) do refaktoryzacji.

## Rozwiązanie

### Jaki wzorzec i dlaczego

Zastosowano **Metodę szablonową (ang. Template Method)** — wzorzec behawioralny:

- Proces rozwiązania każdego problemu składa się z trzech wspólnych, zawsze
  wykonywanych w tej samej kolejności kroków: *pobranie danych → rozwiązanie →
  wyświetlanie*. To dokładnie opisuje podpowiedź z treści zadania: „wzorzec,
  który porządkuje algorytm".
- Każdy problem realizuje kroki inaczej (inne dane, inny algorytm, inna
  prezentacja) — kroki są więc metodami abstrakcyjnymi w klasie bazowej,
  a podklasy dostarczają własne implementacje.
- Kolejność kroków jest zamrożona w klasie bazowej: metoda `run()`
  („metoda szablonowa") ustala sekwencję, więc nie może przypadkiem pójść inaczej.
- Dodanie nowego typu problemu **nie wymaga zmian w istniejącym kodzie**:
  wystarczy nowa podklasa z trzema krokami (zasada otwarte-zamknięte).

### Struktura (UML)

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

Te same diagramy jako gotowe pliki do zajęć:
[`solution/uml-class-diagram.svg`](solution/uml-class-diagram.svg) (wektorowy),
[`solution/uml-class-diagram.png`](solution/uml-class-diagram.png) (rasterowy)
i [`solution/uml-class-diagram.pdf`](solution/uml-class-diagram.pdf) (PDF do wydruków/sprawozdania).

`OptimizationProblem` to abstrakcyjna klasa bazowa (`abc.ABC`); `run()` ma
ustaloną sekwencję `data = get_data()`, `s = solve(data)`, `show_solution(s)`.
Kroki przekazują sobie dane przez parametry, a `get_data()` zawsze buduje
świeże dane (algorytmy mutują wejście).

### Jak uruchomić

```bash
cd solution
python3 optimization.py     # wynik identyczny z oryginalnym optimization.py
python3 test_optimization.py  # samoweryfikujący test (pliki → OK, bez pytest)
```
