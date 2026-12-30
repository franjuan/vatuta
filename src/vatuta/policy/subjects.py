"""Subject identity checks shared by creation tests and execution."""

from typing import Any

from vatuta.policy.models.error_detail import ErrorDetail


def has_valid_identity(subject: Any) -> bool:
    """Check that a selected subject is an object with non-whitespace string `id` and `descriptive_id`.

    Args:
        subject (Any): Selected JSON value.

    Returns:
        bool: True when the subject can be evaluated.
    """
    if not isinstance(subject, dict):
        return False
    return all(isinstance(subject.get(key), str) and len(subject[key].strip()) > 0 for key in ("id", "descriptive_id"))


def normalize_selection(value: Any) -> list[Any]:
    """Normalize a selection result: one object becomes a one-item list.

    Args:
        value (Any): Selected JSON value (already known to be non-null and existing).

    Returns:
        list[Any]: Items to evaluate.
    """
    return value if isinstance(value, list) else [value]


def validate_subjects(subjects: list[Any]) -> tuple[list[dict[str, Any]], list[ErrorDetail]]:
    """Separate valid unique subjects from indexed selection errors."""
    valid: list[dict[str, Any]] = []
    errors: list[ErrorDetail] = []
    seen: set[str] = set()
    for index, subject in enumerate(subjects):
        if not has_valid_identity(subject):
            errors.append(
                ErrorDetail(
                    code="INVALID_SUBJECT",
                    stage="selection",
                    message="Invalid subject identity.",
                    selection_index=index,
                )
            )
        elif subject["id"] in seen:
            errors.append(
                ErrorDetail(
                    code="DUPLICATE_SUBJECT_ID",
                    stage="selection",
                    message="Duplicate subject ID.",
                    subject_id=subject["id"],
                    selection_index=index,
                )
            )
        else:
            seen.add(subject["id"])
            valid.append(subject)
    return valid, errors
