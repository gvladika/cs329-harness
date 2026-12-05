from cs329z_hw1.data import load_emails
from cs329z_hw1.types import Email


class EmailTools:
    def __init__(self):
        self.emails: list[Email] = None

    def search_emails(self, query: str, k: int = 5) -> None:
        self._load_emails()
        pass

    def read_email(self, email_id: str) -> None:
        self._load_emails()
        pass

    def email_qa(self, question: str) -> None:
        self._load_emails()
        pass

    def daily_digest(self, date: str) -> None:
        self._load_emails()
        # pattern = r"^\d{4}-\d{2}-\d{2}$"
        pass

    def _load_emails(self) -> list[Email]:
        if self.emails is None:
            self.emails = load_emails()
