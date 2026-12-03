import json
from collections import Counter
from datetime import date
from pathlib import Path

DATA_FILE = Path(__file__).with_name("expenses.json")


class InvalidAmount(Exception):
    """Raised when an amount is negative or not a number."""


class Expense:
    def __init__(self, amount, category="general", on=None):
        self.amount = self._validate(amount)
        self.category = category
        self.on = on or date.today().isoformat()

    @staticmethod
    def _validate(amount):
        try:
            value = float(amount)
        except (TypeError, ValueError):  # specific errors, never a bare except
            raise InvalidAmount(f"Not a number: {amount!r}") from None
        if value < 0:
            raise InvalidAmount(f"Amount cannot be negative: {value}")
        return value

    def to_dict(self):
        return {"amount": self.amount, "category": self.category, "on": self.on}

    def __repr__(self):
        return f"Expense({self.amount}, {self.category!r}, {self.on!r})"


class RecurringExpense(Expense):
    def __init__(self, amount, category="general", on=None, every="month"):
        super().__init__(amount, category, on)  # forget this -> AttributeError later
        self.every = every


def load_expenses():
    if not DATA_FILE.exists():
        return []
    with open(DATA_FILE, encoding="utf-8") as f:
        return [Expense(**row) for row in json.load(f)]


def save_expenses(expenses):
    with open(DATA_FILE, "w", encoding="utf-8") as f:  # "w" wipes the file first
        json.dump([e.to_dict() for e in expenses], f, indent=2)


def add_expense(expenses, amount, category="general", on=None):
    expense = Expense(amount, category, on)
    expenses.append(expense)
    return expense


def add_many(expenses, *amounts, **options):
    return [add_expense(expenses, a, **options) for a in amounts]


if __name__ == "__main__":
    expenses = load_expenses()
    add_expense(expenses, 250, "food")
    add_expense(expenses, "1200", "rent")
    add_expense(expenses, 90)  # default category
    add_many(expenses, 400, 120, category="food")  # *args + **kwargs

    for bad in (-5, "abc"):
        try:
            add_expense(expenses, bad)
        except InvalidAmount as err:
            print("Rejected:", err)
        finally:
            print("checked", bad)

    save_expenses(expenses)

    big = [e for e in expenses if e.amount > 200]  # list comprehension
    categories = {e.category for e in expenses}  # set comprehension
    totals = {
        c: sum(e.amount for e in expenses if e.category == c) for c in categories
    }  # dict comp

    print("Above 200:", big)
    print("Totals:", totals)
    print("Most frequent:", Counter(e.category for e in expenses).most_common(2))
    print("Biggest first:", sorted(expenses, key=lambda e: e.amount, reverse=True)[:3])
    print("Recurring:", RecurringExpense(999, "rent").every)
