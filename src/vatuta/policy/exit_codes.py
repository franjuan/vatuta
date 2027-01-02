"""Process exit codes shared by the CLI and the Agent Skill scripts."""

from vatuta.policy.models.error_detail import ErrorDetail

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_INPUT = 2

INPUT_ERROR_CODES = frozenset(
    {
        "NO_CONTROLS_MATCHED",
        "INVALID_CONTROL_FILE",
        "DUPLICATE_CONTROL_ID",
        "PARAMETER_CONFLICT",
        "MISSING_PARAMETER",
        "INVALID_PARAMETER_VALUE",
        "INVALID_REQUEST",
        "INVALID_POLICY_INPUT",
        "CONFIGURATION_ERROR",
    }
)

# Control- and subject-level diagnostics are part of a successful run's findings, not a process failure.
CONTROL_LEVEL_CODES = frozenset({"VIOLATION_MESSAGE_RENDER_ERROR"})


def exit_code_for(global_errors: list[ErrorDetail], control_errors: list[ErrorDetail] | None = None) -> int:
    """Map errors to the documented exit code.

    Args:
        global_errors (list[ErrorDetail]): Top-level (request or invocation) errors.
        control_errors (list[ErrorDetail] | None): Control and subject errors from results.

    Returns:
        int: `2` for input/filter/schema/config errors, `1` for any other technical error, else `0`.
    """
    all_errors = list(global_errors) + list(control_errors or [])
    if any(error.code == "TRACE_WRITE_FAILED" for error in global_errors):
        return EXIT_RUNTIME
    if any(error.code in INPUT_ERROR_CODES for error in global_errors):
        return EXIT_INPUT
    return EXIT_RUNTIME if all_errors else EXIT_OK
