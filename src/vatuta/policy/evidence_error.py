"""Control-level evidence failure."""


class EvidenceError(Exception):
    """Evidence acquisition failure isolated to the affected control.

    Attributes:
        code (str): Stable error code, for example `EVIDENCE_TOOL_ERROR`.
        message (str): Safe, human-readable description (never a raw payload or secret).
    """

    def __init__(self, code: str, message: str) -> None:
        """Create the error.

        Args:
            code (str): Stable error code.
            message (str): Safe description.
        """
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
