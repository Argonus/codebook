# Raport — funkcja „Hello Word” w AWS Lambda

**Autor:** Piotr Rybarczyk  
**Grupa:** MZ101  
**Numer albumu:** 10117  
**Przedmiot:** Cloud Computing  
**Data uruchomienia i opracowania raportu:** 26.11.2026

**Streszczenie.** Raport dokumentuje utworzenie, uruchomienie i weryfikację funkcji w usłudze AWS Lambda. Funkcja napisana w języku Python zwraca oraz zapisuje do logu napis „Hello Word. Tutaj nowy użytkownik AWS Lambda: Rybarczyk Piotr Grupa: MZ101”. Wynik wywołania i log wykonania pobrano z AWS i zamieszczono w raporcie bez zmian.

## 1. Cel i zakres zadania

Zadanie obejmowało:

1. napisanie funkcji wyświetlającej napis `"Hello Word. Tutaj nowy użytkownik AWS Lambda: " + {TwojeNazwisko} + " " + {TwojeImie} + " Grupa: " + {TwojaGrupa}`,
2. uruchomienie kodu w AWS Lambda,
3. odnalezienie w wynikach zwracanego tekstu „Hello…”,
4. zarejestrowanie logu wykonania,
5. udokumentowanie całości w raporcie.

Pisownię „Hello Word” zachowano dokładnie tak, jak w treści polecenia.

## 2. Wykorzystane usługi i technologie

| Element | Zastosowane rozwiązanie |
| --- | --- |
| Usługa obliczeniowa | AWS Lambda |
| Konto | Prywatne konto AWS (`123306104704`) |
| Region | Frankfurt — `eu-central-1` |
| Nazwa funkcji | `piotr-10117-hello-lambda` |
| Język i środowisko uruchomieniowe | Python 3.13 (`python3.13`), architektura `x86_64` |
| Handler | `lambda_function.lambda_handler` |
| Pamięć / limit czasu | 128 MB / 3 s |
| Rola wykonawcza IAM | `piotr-10117-hello-lambda-role` z polityką `AWSLambdaBasicExecutionRole` |
| Logi | Amazon CloudWatch Logs, grupa `/aws/lambda/piotr-10117-hello-lambda` |
| Narzędzie wdrożeniowe | AWS CLI v2, profil `studia` |

Rola wykonawcza pozwala funkcji zapisywać logi w CloudWatch. Funkcja nie korzysta z żadnych innych usług AWS.

## 3. Architektura rozwiązania

```mermaid
flowchart LR
    admin["Administrator<br/>AWS CLI — profil studia"]

    subgraph aws["Amazon Web Services — eu-central-1 (Frankfurt)"]
        iam["IAM<br/>piotr-10117-hello-lambda-role"]
        lambda["AWS Lambda<br/>piotr-10117-hello-lambda<br/>Python 3.13"]
        logs[("CloudWatch Logs<br/>/aws/lambda/piotr-10117-hello-lambda")]
    end

    admin -->|create-function, invoke| lambda
    lambda -->|wynik wywołania — tekst Hello…| admin
    iam -.->|rola wykonawcza| lambda
    lambda -->|print → log wykonania| logs
    admin -->|get-log-events| logs
```

*Rysunek 1. Przepływ wdrożenia, wywołania funkcji i odczytu logów.*

## 4. Kod funkcji

Plik `lambda_function.py`:

```python
LAST_NAME = "Rybarczyk"
FIRST_NAME = "Piotr"
GROUP = "MZ101"


def lambda_handler(event, context):
    message = (
        "Hello Word. Tutaj nowy użytkownik AWS Lambda: "
        + LAST_NAME + " " + FIRST_NAME + " Grupa: " + GROUP
    )
    print(message)
    return message
```

Funkcja wykonuje dwie czynności. Instrukcja `print` zapisuje napis do logu wykonania (CloudWatch Logs), a `return` przekazuje ten sam napis jako wynik wywołania funkcji.

## 5. Przebieg wdrożenia i uruchomienia

Wszystkie kroki wykonano z użyciem AWS CLI. Kroki 2–4 automatyzuje skrypt `deploy.sh`, a logowanie oraz odczyt z CloudWatch Logs wykonano osobnymi poleceniami.

1. Zalogowano się do prywatnego konta AWS i ustawiono region Frankfurt:

   ```sh
   aws configure set region eu-central-1 --profile studia
   aws login --profile studia
   ```

2. Utworzono rolę IAM `piotr-10117-hello-lambda-role`, której zaufanym podmiotem jest usługa `lambda.amazonaws.com`, i dołączono do niej zarządzaną politykę `AWSLambdaBasicExecutionRole`.
3. Spakowano kod do archiwum `function.zip` i utworzono funkcję:

   ```sh
   aws lambda create-function --function-name piotr-10117-hello-lambda \
     --runtime python3.13 --handler lambda_function.lambda_handler \
     --role arn:aws:iam::123306104704:role/piotr-10117-hello-lambda-role \
     --zip-file fileb://function.zip
   ```

   Pierwsza próba zakończyła się błędem `The role defined for the function cannot be assumed by Lambda`. Jest to typowe zachowanie AWS: nowo utworzona rola IAM staje się dostępna dla Lambdy z kilkusekundowym opóźnieniem. Skrypt ponowił próbę po 10 sekundach i funkcja została utworzona. Jej stan to `Active`.

4. Wywołano funkcję z prośbą o dołączenie końcówki logu do odpowiedzi:

   ```sh
   aws lambda invoke --function-name piotr-10117-hello-lambda \
     --log-type Tail --query LogResult --output text response.json \
     | base64 --decode
   ```

5. Pobrano zapis tego samego wykonania z CloudWatch Logs:

   ```sh
   aws logs get-log-events \
     --log-group-name /aws/lambda/piotr-10117-hello-lambda \
     --log-stream-name '2026/11/26/[$LATEST]2b2feb99b46a4c1d9247239ecf2a6a01'
   ```

## 6. Wynik wywołania funkcji

Zawartość pliku `response.json`, czyli wartość zwrócona przez funkcję:

```json
"Hello Word. Tutaj nowy użytkownik AWS Lambda: Rybarczyk Piotr Grupa: MZ101"
```

Zwracany tekst zawiera wymagany napis „Hello…” z nazwiskiem, imieniem i grupą. Polskie znaki (np. „ż” w słowie „użytkownik”) zostały zwrócone poprawnie.

## 7. Log wykonania

### 7.1. Końcówka logu zwrócona przez `invoke --log-type Tail`

```text
START RequestId: 96885bdf-185e-4ede-8349-082130dea168 Version: $LATEST
Hello Word. Tutaj nowy użytkownik AWS Lambda: Rybarczyk Piotr Grupa: MZ101
END RequestId: 96885bdf-185e-4ede-8349-082130dea168
REPORT RequestId: 96885bdf-185e-4ede-8349-082130dea168	Duration: 2.04 ms	Billed Duration: 84 ms	Memory Size: 128 MB	Max Memory Used: 31 MB	Init Duration: 81.89 ms
```

### 7.2. Log w Amazon CloudWatch Logs

Grupa logów: `/aws/lambda/piotr-10117-hello-lambda`  
Strumień: `2026/11/26/[$LATEST]2b2feb99b46a4c1d9247239ecf2a6a01`

| Czas (CET, 26.11.2026) | Wpis |
| --- | --- |
| 19:42:14.825 | `INIT_START Runtime Version: python:3.13.mainlinev2.v86 Runtime Version ARN: arn:aws:lambda:eu-central-1::runtime:94107394b7943d336b78c01af71e42f453f8186ba74ab877f115e1908ea07783` |
| 19:42:14.910 | `START RequestId: 96885bdf-185e-4ede-8349-082130dea168 Version: $LATEST` |
| 19:42:14.911 | `Hello Word. Tutaj nowy użytkownik AWS Lambda: Rybarczyk Piotr Grupa: MZ101` |
| 19:42:14.929 | `END RequestId: 96885bdf-185e-4ede-8349-082130dea168` |
| 19:42:14.929 | `REPORT RequestId: 96885bdf-185e-4ede-8349-082130dea168 Duration: 2.04 ms Billed Duration: 84 ms Memory Size: 128 MB Max Memory Used: 31 MB Init Duration: 81.89 ms` |

### 7.3. Interpretacja logu

| Wpis | Znaczenie |
| --- | --- |
| `INIT_START` | Zimny start — Lambda przygotowała nowe środowisko Python 3.13 dla funkcji. |
| `START` | Początek obsługi wywołania o identyfikatorze `96885bdf-…`. |
| Linia „Hello Word…” | Napis wypisany przez `print` w kodzie funkcji. |
| `END` | Zakończenie obsługi wywołania. |
| `REPORT` | Podsumowanie: czas wykonania kodu 2,04 ms, inicjalizacja środowiska 81,89 ms, czas rozliczeniowy 84 ms, wykorzystane 31 MB z przydzielonych 128 MB. |

Identyfikator żądania (`RequestId`) jest taki sam w odpowiedzi `invoke` i w CloudWatch Logs. Potwierdza to, że oba zapisy dotyczą tego samego wykonania funkcji.

## 8. Weryfikacja

| Wymaganie | Kryterium | Wynik |
| --- | --- | --- |
| Kod funkcji | Funkcja w języku akceptowanym przez Lambda (Python 3.13) | Spełnione |
| Uruchomienie w AWS Lambda | Funkcja `piotr-10117-hello-lambda` w stanie `Active`, wywołanie bez błędu | Spełnione |
| Tekst „Hello…” w wynikach | `response.json` zawiera pełny wymagany napis | Spełnione |
| Log wykonania | Wpisy `START` / napis / `END` / `REPORT` w odpowiedzi `invoke` i w CloudWatch Logs | Spełnione |
| Raport | Niniejszy dokument | Spełnione |

## 9. Zrzuty ekranu

![Konto, region i konfiguracja funkcji odczytane przez AWS CLI](zrzuty/1-identity.png)

*Rysunek 2. Konto, region i konfiguracja funkcji `piotr-10117-hello-lambda`.*

![Kod funkcji w terminalu](zrzuty/2-code.png)

*Rysunek 3. Kod funkcji (`cat lambda_function.py`).*

![Wynik wywołania i końcówka logu](zrzuty/3-result.png)

*Rysunek 4. Wynik wywołania (`response.json`) i końcówka logu z `invoke --log-type Tail`.*

![Log wykonania w CloudWatch Logs](zrzuty/4-cloudwatch.png)

*Rysunek 5. Log wykonania odczytany z Amazon CloudWatch Logs (czas w UTC).*

## 10. Wynik realizacji

Funkcję napisano w języku Python, wdrożono w AWS Lambda w regionie Frankfurt i uruchomiono. W wyniku wywołania funkcja zwróciła napis „Hello Word. Tutaj nowy użytkownik AWS Lambda: Rybarczyk Piotr Grupa: MZ101”. Ten sam napis wraz z wpisami `START`, `END` i `REPORT` zarejestrowano w logu wykonania w Amazon CloudWatch Logs.

## 11. Dokumentacja

- [AWS Lambda — tworzenie funkcji w Pythonie](https://docs.aws.amazon.com/lambda/latest/dg/lambda-python.html)
- [AWS Lambda — rola wykonawcza](https://docs.aws.amazon.com/lambda/latest/dg/lambda-intro-execution-role.html)
- [AWS Lambda — logi w CloudWatch](https://docs.aws.amazon.com/lambda/latest/dg/monitoring-cloudwatchlogs.html)
- [AWS CLI — `lambda invoke`](https://docs.aws.amazon.com/cli/latest/reference/lambda/invoke.html)
