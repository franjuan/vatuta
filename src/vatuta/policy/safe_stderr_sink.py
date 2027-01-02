"""Policy-specific MCP stderr sink that never emits raw container text."""

import logging
import os
from typing import Any

from vatuta.utils.logging_config import LoggerWriter

_CHUNK_BYTES = 4096


class SafeStderrSink(LoggerWriter):
    """Drain container stderr and log only safe status, never the content.

    Container diagnostics may contain credentials or evidence, so ordinary logs only learn that output was produced
    (once) and how many bytes were discarded when the stream closed.
    """

    def __init__(self, logger: logging.Logger, level: int = logging.INFO) -> None:
        """Create the sink.

        Args:
            logger (logging.Logger): Per-server logger; only its name is used in status messages.
            level (int): Level for the one-time status message.
        """
        super().__init__(logger, level)
        self.suppressed_bytes = 0

    def _count(self, size: int) -> None:
        if self.suppressed_bytes == 0 and size > 0:
            self.logger.log(
                self.level, "MCP server %s wrote diagnostics to stderr (content suppressed)", self.logger.name
            )
        self.suppressed_bytes += size

    def _read_pipe(self, read_fd: int) -> None:
        """Discard everything read from the pipe, counting bytes."""
        try:
            while True:
                chunk = os.read(read_fd, _CHUNK_BYTES)
                if not chunk:
                    break
                self._count(len(chunk))
        except OSError:
            pass
        finally:
            os.close(read_fd)
        self.logger.debug("MCP server %s stderr closed (%d bytes suppressed)", self.logger.name, self.suppressed_bytes)

    def write(self, s: Any) -> int:
        """Count and discard text written through the Python-level stream API.

        Args:
            s (Any): Text written to the stream.

        Returns:
            int: Number of characters accepted.
        """
        text = str(s)
        self._count(len(text.encode("utf-8", errors="replace")))
        return len(text)

    def flush(self) -> None:
        """Do nothing: no content is buffered."""
