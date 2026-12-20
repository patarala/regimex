"""Architecture descriptors for isolated registry and service tests."""

from regimex.model_registry import (
    ArchitectureDescriptor,
    LogisticParameters,
    baseline_descriptor,
)


def descriptor_fixture(**changes: object) -> ArchitectureDescriptor:
    """Start with an unavailable baseline so all executable hooks change together."""
    values = baseline_descriptor().model_dump()
    values["parameters_model"] = LogisticParameters
    values.update(
        backend_factory=None,
        worker_probe=None,
        inference_probe=None,
        unavailable_reason="fixture unavailable",
    )
    values.update(changes)
    return ArchitectureDescriptor.model_validate(values)
