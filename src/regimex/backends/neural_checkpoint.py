"""CPU training snapshots. All tensor shapes come from freshly built modules."""

import sys
from dataclasses import dataclass
from io import BytesIO
from typing import Annotated, Any, Literal, Self

import numpy as np
import torch
from pydantic import Field, JsonValue
from torch import Tensor, nn

from regimex.canonical_json import content_hash, json_bytes
from regimex.contracts import StrictModel
from regimex.training_recovery import MAX_CHECKPOINT_BYTES, TrainingRecovery

type Weights = tuple[dict[str, Tensor], ...]
type History = list[dict[str, JsonValue]]
type Models = tuple[nn.Module, ...]
type Optimizers = tuple[torch.optim.AdamW, ...]


@dataclass(frozen=True, slots=True)
class NeuralRecovery:
    """Bind the checkpoint store to the features and data selection used for this fit."""

    store: TrainingRecovery
    input_signature: str

    @classmethod
    def bind(cls, store: TrainingRecovery | None, input_signature: str) -> Self | None:
        return cls(store, input_signature) if store is not None else None


class _Header(StrictModel):
    version: Literal[1] = 1
    layout: str
    history: Annotated[History, Field(min_length=1, max_length=32_000)]
    permutation_state: dict[str, Any]
    optimizer_steps: list[Annotated[int, Field(gt=0)] | None]
    has_best: bool


def _layout(models: Models, input_signature: str) -> str:
    # A new price transform can preserve every tensor shape and still
    # invalidate optimizer moments and previously selected weights.
    return content_hash(
        [
            input_signature,
            sys.byteorder,
            str(torch.__version__),
            np.__version__,
            [
                [(name, list(t.shape), str(t.dtype)) for name, t in model.state_dict().items()]
                for model in models
            ],
        ]
    )


def _write(stream: BytesIO, value: Tensor) -> None:
    if stream.tell() + value.nbytes > MAX_CHECKPOINT_BYTES:
        raise ValueError("Training checkpoint size limit exceeded")
    stream.write(value.detach().contiguous().numpy().tobytes())


def encode(
    models: Models,
    optimizers: Optimizers,
    best: Weights,
    history: History,
    permutation_state: dict[str, Any],
    *,
    input_signature: str,
) -> bytes:
    states = [
        optimizer.state.get(parameter)
        for model, optimizer in zip(models, optimizers, strict=True)
        for parameter in model.parameters()
    ]
    header = _Header(
        layout=_layout(models, input_signature),
        history=history,
        permutation_state=permutation_state,
        optimizer_steps=[int(state["step"]) if state else None for state in states],
        has_best=bool(best),
    )
    stream = BytesIO()
    stream.write(json_bytes(header.model_dump(mode="json")))
    _write(stream, torch.default_generator.get_state())
    for module in models:
        for tensor in module.state_dict().values():
            _write(stream, tensor)
    for weights in best:
        for tensor in weights.values():
            _write(stream, tensor)
    for state in states:
        if state is not None:
            _write(stream, state["exp_avg"])
            _write(stream, state["exp_avg_sq"])
    return stream.getvalue()


@dataclass(slots=True)
class SavedTraining:
    history: History
    current: Weights
    best: Weights
    moments: list[dict[str, Tensor] | None]
    torch_rng: Tensor
    permutation_state: dict[str, Any]

    def restore(self, models: Models, optimizers: Optimizers, rng: np.random.Generator) -> None:
        moments = iter(self.moments)
        for model, optimizer, state in zip(models, optimizers, self.current, strict=True):
            model.load_state_dict(state)
            # Optimizer keys are parameter objects. Rebind the saved moments to
            # this attempt's instances, keeping its verified AdamW configuration.
            for parameter in model.parameters():
                saved = next(moments)
                if saved is not None:
                    optimizer.state[parameter] = saved
        rng.bit_generator.state = self.permutation_state
        torch.default_generator.set_state(self.torch_rng)


def decode(payload: bytes, models: Models, *, input_signature: str) -> SavedTraining:
    if len(payload) > MAX_CHECKPOINT_BYTES:
        raise ValueError("Training checkpoint size limit exceeded")
    offset = payload.index(b"\n") + 1
    header = _Header.model_validate_json(payload[:offset])
    if header.layout != _layout(models, input_signature):
        raise ValueError("Incompatible checkpoint inputs or tensor layout")
    view = memoryview(payload)

    def read(template: Tensor) -> Tensor:
        nonlocal offset
        end = offset + template.nbytes
        if end > len(view):
            raise ValueError("Incomplete checkpoint tensor")
        storage = bytearray(view[offset:end])
        offset = end
        tensor = torch.frombuffer(storage, dtype=template.dtype).view_as(template)
        if not torch.isfinite(tensor).all():
            raise ValueError("Invalid checkpoint tensor")
        return tensor

    def weights() -> Weights:
        return tuple(
            {key: read(value) for key, value in model.state_dict().items()} for model in models
        )

    # Validate random states on isolated generators before changing live state.
    torch_rng = read(torch.default_generator.get_state())
    torch.Generator().set_state(torch_rng)
    generator = np.random.default_rng(0).bit_generator
    generator.state = header.permutation_state
    current = weights()
    best = weights() if header.has_best else ()
    moments: list[dict[str, Tensor] | None] = []
    parameters = (p for model in models for p in model.parameters())
    for parameter, step in zip(parameters, header.optimizer_steps, strict=True):
        if step is None:
            moments.append(None)
            continue
        mean, square = read(parameter), read(parameter)
        if torch.any(square < 0):
            raise ValueError("Invalid AdamW second moment")
        moments.append(
            {"step": torch.tensor(step, dtype=torch.float32), "exp_avg": mean, "exp_avg_sq": square}
        )
    if offset != len(view):
        raise ValueError("Unexpected trailing checkpoint data")
    return SavedTraining(header.history, current, best, moments, torch_rng, dict(generator.state))
