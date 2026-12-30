"""Exception raised by expression adapters and message rendering."""


class ExpressionError(Exception):
    """A JSONata, CEL, or template failure that callers map to a control or subject `ERROR`."""
