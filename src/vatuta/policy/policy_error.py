"""Exception carrying structured policy errors."""

from typing import Optional

from vatuta.policy.models.error_detail import ErrorDetail


class PolicyError(Exception):
    """Raised for an input, selection, or persistence failure with its process exit code."""

    def __init__(self, errors: list[ErrorDetail], exit_code: int = 2, invocation_id: Optional[str] = None) -> None:
        """Initialize the error.

        Args:
            errors (list[ErrorDetail]): One or more structured errors.
            exit_code (int): Process exit code (`1` runtime, `2` input).
            invocation_id (Optional[str]): Invocation that raised the error, when known.
        """
        super().__init__("; ".join(f"{e.code}: {e.message}" for e in errors))
        self.errors = errors
        self.exit_code = exit_code
        self.invocation_id = invocation_id
