"""Vatuta - Virtual Assistant for Task Understanding, Tracking & Automation."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("vatuta")
except PackageNotFoundError:  # pragma: no cover - fallback when running from an uninstalled checkout
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
