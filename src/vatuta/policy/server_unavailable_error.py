"""Required MCP server unavailability (stops the whole operation)."""


class ServerUnavailableError(Exception):
    """A required MCP server could not start, disconnected, or timed out.

    Attributes:
        server (str): Name of the unavailable server.
        message (str): Safe, redacted description of the failure.
    """

    def __init__(self, server: str, message: str) -> None:
        """Create the error.

        Args:
            server (str): Name of the unavailable server.
            message (str): Safe description (no raw payloads or secrets).
        """
        super().__init__(f"MCP server '{server}' is unavailable: {message}")
        self.server = server
        self.message = message
