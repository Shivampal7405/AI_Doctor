"""Run from the project folder: python -m tests.test_review"""
from dataclasses import replace
from datetime import date

from review import Visit, problems_with, render_page
from review.prescription import filled, for_print

NOTE = "PLAN\n  Medicines:\n    - Dolo 650 thrice daily\n  Advice and referral:\n    - Rest"
GOOD = Visit("Dr. A", "MH-1", "Test Patient", 45, None, NOTE, [("Paracetamol", "650 mg thrice daily")], True)


def main():
    assert problems_with(GOOD) == []
    for bad in (
        {"note": " "}, {"note": "x [CHECK: not found in transcript]"}, {"doctor": ""}, {"registration": " "},
        {"patient": ""}, {"age": None}, {"medicines": [("Paracetamol", "")]}, {"confirmed": False},
        {"age": 4},  # child with no weight
    ):
        assert problems_with(replace(GOOD, **bad)), bad
    assert problems_with(replace(GOOD, age=4, weight=16)) == []
    assert problems_with(replace(GOOD, age=4, medicines=[], confirmed=False)) == []

    assert filled([["", ""], [None, None], [" a ", "b"]]) == [("a", "b")]
    assert for_print(NOTE) == "PLAN\n  Advice and referral:\n    - Rest"
    assert for_print("OBJECTIVE\n  Not discussed.\n\nPLAN\n  Medicines:\n    - X") == ""
    page = render_page(replace(GOOD, patient="<script>x</script>"), date(2026, 12, 27))
    assert "<script>" not in page and "27-12-2026" in page and "Dolo 650" not in page
    print("all tests passed")


if __name__ == "__main__":
    main()
