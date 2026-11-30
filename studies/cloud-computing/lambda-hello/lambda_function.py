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
