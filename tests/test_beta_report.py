"""The beta report must stay read-only and never return who someone is."""
import re
from pathlib import Path

SQL = (Path(__file__).parent.parent / "scripts" / "beta_report.sql").read_text()
CODE = re.sub(r"--.*", "", SQL).lower()


def test_is_one_read_only_query():
    assert CODE.strip().startswith("with ")
    assert CODE.count(";") == 1
    assert not re.search(r"\b(insert|update|delete|drop|alter|create|grant|truncate)\b", CODE)


def test_returns_totals_only():
    assert "select step, total from" in CODE
