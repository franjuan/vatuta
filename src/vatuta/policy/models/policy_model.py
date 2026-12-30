"""Base model with strict fields and presence-aware serialization."""

from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, SerializerFunctionWrapHandler, model_serializer


class PolicyModel(BaseModel):
    """Strict base model (`extra='forbid'`) for every policy contract.

    Subclasses may list optional fields to drop from serialized output either when they were never set
    (`omit_when_unset`, keeps an explicit `null`) or when their value is `None` (`omit_when_none`).
    """

    model_config = ConfigDict(extra="forbid")

    omit_when_unset: ClassVar[tuple[str, ...]] = ()
    omit_when_none: ClassVar[tuple[str, ...]] = ()

    @model_serializer(mode="wrap")
    def _omit_absent_fields(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        if not isinstance(data, dict):
            return data
        for name in self.omit_when_unset:
            if name not in self.model_fields_set:
                data.pop(name, None)
        for name in self.omit_when_none:
            if data.get(name, "") is None:
                data.pop(name, None)
        return data
