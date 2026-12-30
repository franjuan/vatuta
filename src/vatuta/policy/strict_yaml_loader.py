"""Safe YAML loader rejecting ambiguous duplicate mapping keys."""

from typing import Any

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode


class StrictYAMLLoader(yaml.SafeLoader):
    """Reject duplicate keys before constructing a mapping."""

    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[Any, Any]:
        """Construct a mapping only when each key is unique and hashable."""
        self.flatten_mapping(node)
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                if key in seen:
                    raise ConstructorError(
                        "while constructing a mapping", node.start_mark, "duplicate key", key_node.start_mark
                    )
                seen.add(key)
            except TypeError as exc:
                raise ConstructorError(
                    "while constructing a mapping", node.start_mark, "unhashable key", key_node.start_mark
                ) from exc
        return super().construct_mapping(node, deep=deep)
