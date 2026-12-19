"""Model failures the supervisor can classify before importing a backend."""


class RegistryError(ValueError):
    """An installed architecture has an invalid or incompatible contract."""


class NoValidationDirections(ValueError):
    def __init__(self) -> None:
        super().__init__(
            "Model selection requires at least one validation interval with an observed direction."
        )
