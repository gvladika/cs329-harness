import json
import re

from cs329z_hw1.data import email_text, load_emails
from cs329z_hw1.retrievals.email_rag import answer_query
from cs329z_hw1.types import Email, LMCallable
from cs329z_hw1.retrievals.retriever import build_bm25_index, search_bm25
from cs329z_hw1.classifiers.priority import generate_digest


class EmailTools:
    DATE_PATTERN: str = r"^\d{4}-\d{2}-\d{2}$"

    def __init__(self, lm: LMCallable):
        self.lm = lm
        self.emails: list[Email] | None = None
        self.index: dict | None = None

    def search_emails(self, query: str, k: int = 5) -> str:
        emails = self._search(query, k)

        return json.dumps(
            [
                {
                    "email_id": email["id"],
                    "subject": email["subject"],
                    "from": email["from"],
                    "date": email["date"],
                }
                for email in emails
            ]
        )

    def read_email(self, email_id: str) -> str:
        self._load_emails()

        email = self.emails_by_id.get(email_id)

        if email is None:
            raise LookupError(f"Unknown email ID: {email_id}")

        return json.dumps(email)

    def email_qa(self, question: str) -> str:
        self._load_emails()
        self._build_index()

        reply: dict = answer_query(question, self._search, self.lm)
        return json.dumps(reply)

    def daily_digest(self, date: str) -> str:
        self._load_emails()

        if not re.fullmatch(self.DATE_PATTERN, date):
            return f"Invalid date format provided to daily_digest tool. Expected pattern: {self.DATE_PATTERN}, got: {date}"

        date_emails = [email for email in self.emails if email["date"].startswith(date)]
        digest = generate_digest(date_emails, self.lm)
        return digest

    def _load_emails(self) -> None:
        if self.emails is None:
            self.emails = load_emails()

            self.emails_by_id = {email["id"]: email for email in self.emails}

    def _build_index(self) -> None:
        if self.index is None:
            self._load_emails()
            docs = [email_text(email) for email in self.emails]
            self.index = build_bm25_index(docs)

    def _search(self, query: str, k: int = 5) -> list[Email]:
        self._load_emails()
        self._build_index()

        # top-k ``(doc_id, score)`` pairs
        bm25_result: list[tuple[int, float]] = search_bm25(self.index, query, k)
        return [self.emails[doc_id] for doc_id, score in bm25_result]
