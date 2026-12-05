# "search_emails": {
#     "parameters": _schema({"query": _STRING, "k": _K}, ["query"]),
#     "read_only": True,
# },
def search_emails(query: str, k: int = 5) -> None:
    pass


def read_email(email_id: str) -> None:
    pass


def email_qa(question: str) -> None:
    pass


def daily_digest(date: str) -> None:
    # pattern = r"^\d{4}-\d{2}-\d{2}$"
    pass
