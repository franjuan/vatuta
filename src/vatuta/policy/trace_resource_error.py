"""Exception for invalid, missing, or out-of-bounds trace resources."""


class TraceResourceError(Exception):
    """Raised by `read_trace` for a missing, malformed, or escaping trace URI."""
