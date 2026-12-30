"""Concise JSONata (jsonata-python + RE2) reference shared by JSONata-authoring signatures."""

from typing import TypeVar

import dspy

_S = TypeVar("_S", bound=type[dspy.Signature])

JSONATA_REFERENCE = """JSONata Quick Reference (jsonata-python + RE2 engine):
- Return raw JSONata expression text only (never wrap in markdown fences or outer quotes).
- Operators: equality `=` and `!=` (never `==`/`!==`); booleans `and`, `or`, `$not(x)` (never `&&`, `||`, `!`, or bare
  `not(x)`); string concatenation `&` (never `+`); membership `x in arr`; ternary `cond ? a : b`.
- Blocks & lambdas: `{ ... }` is ONLY an object literal. Multi-statement blocks with `$var := ...;` MUST be wrapped in
  parentheses `( $a := ...; $b := ...; $result )`, including inside lambdas: `function($x) { ( $a := ...; $result ) }`.
- Root vs. item scope: inside `arr[...]` predicates or `arr.{...}` projections, `$` is the current element so bare
  `parameters` resolves to `$.parameters` (undefined). Always use `$$.parameters.<name>` / `$$.evidence.<name>` or bind
  `$params := parameters` in an outer `(...)` block.
- Singleton unwrapping: JSONata unwraps 1-element results of paths, filters, `$map`, and `$filter` into a scalar. For
  any field or variable that must always be a JSON array (0, 1, or many items), wrap it with `$append([], expr)` (never
  `[expr]`, which double-wraps multi-item arrays into `[[...]]`).
- Allowed functions ONLY:
  - Collections/types: `$count`, `$append`, `$filter(arr, fn)`, `$map(arr, fn)`, `$reduce`, `$distinct`, `$sort`,
    `$reverse`, `$exists`, `$type(x)` (`"array"`, `"object"`, `"string"`, `"number"`, `"boolean"`, `"null"`), `$keys`,
    `$lookup`, `$merge`, `$sift`.
  - Strings/numbers: `$string`, `$number`, `$boolean`, `$lowercase`, `$uppercase`, `$trim`, `$length`,
    `$substring(s, start, len?)`, `$substringBefore(s, sep)`, `$substringAfter(s, sep)`, `$contains(s, pat)`,
    `$split(s, pat)`, `$join(arr, sep)`, `$replace`, `$match(s, /regex/)` (returns `[{"match": ..., "groups": [...]}]`).
  - DO NOT USE non-existent JS functions `$some`, `$every`, `$find`, `$includes`, `$startsWith`, `$endsWith`,
    `$isArray`, or `not(...)`:
    - Any match: `$count($filter(arr, function($x) { ... })) > 0`
    - Every match: `$count($filter(arr, function($x) { ... })) = $count(arr)`
    - Prefix match: `$substring(s, 0, $length(p)) = p` (or `$substringBefore(s, "-") = p`)
  - FORBIDDEN functions (rejected at compile time): `$eval`, `$now`, `$millis`, `$random`, `$shuffle`.
- RE2 regexes: `/pattern/` literals support ONLY `/i` and `/m` flags (NEVER `/g`; `$match`/`$split` already match all
  occurrences, and RE2 forbids lookahead/lookbehind/backreferences). `$match` requires a static `/regex/` literal, not
  a dynamic string; for dynamic patterns built from parameters, match tokens with `$substringBefore` / `=` or project
  raw strings onto `subject` and check `.matches(...)` in CEL."""


def with_jsonata_reference(signature: _S) -> _S:
    """Append `JSONATA_REFERENCE` to a DSPy `Signature` docstring while preserving its class identity."""
    base = (signature.__doc__ or "").strip()
    signature.__doc__ = f"{base}\n\n{JSONATA_REFERENCE}"
    return signature
