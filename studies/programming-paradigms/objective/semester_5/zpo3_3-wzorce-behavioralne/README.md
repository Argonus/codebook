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
