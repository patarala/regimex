"""Run a reproducible sequence of local fits without opening the test partition."""

import logging
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from regimex import __version__
from regimex.admin_contracts import GenerationSpec, RawGenerationPlan, SplitPolicy
from regimex.application.experiment_data import (
    EXPERIMENT_OWNER,
    ExperimentData,
    require_selection_population,
)
from regimex.application.scratch import private_computation_file
from regimex.application.training import CandidateTrainingResult, TrainingRequest, TrainingSession
from regimex.contracts import MAX_INPUT_BYTES, Identifier, StrictModel
from regimex.directions import DEFAULT_ANALYSIS_PROFILE, TRAINING_PROFILES
from regimex.json_input import check_json
from regimex.mixed_scores import MIXED_SELECTION_PROTOCOL
from regimex.model_bundles import verify_model_bundle
from regimex.model_registry import (
    ArchitectureId,
    ArchitectureRegistry,
    InferenceRuntime,
    TrainingPolicySpec,
    TrainingRuntime,
    resolve_training_policy,
)
from regimex.storage import (
    content_hash,
    digest,
    json_bytes,
    output_directory,
    read_file,
    write_new_file,
)
from regimex.terminal_training import register_completed_bundle

log = logging.getLogger(__name__)


class Trial(StrictModel):
    name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")]
    architecture_id: ArchitectureId
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    policy: TrainingPolicySpec | None = None

    def resolve(self, registry: ArchitectureRegistry) -> Self:
        descriptor = registry.get(self.architecture_id)
        policy = resolve_training_policy(
            descriptor.architecture_id, self.policy or descriptor.default_training_policy
        )
        descriptor.validate_training_policy(policy)
        return self.model_copy(
            update={
                "architecture_id": descriptor.architecture_id,
                "parameters": descriptor.validate_parameters(self.parameters).model_dump(
                    mode="json"
                ),
                "policy": policy,
            }
        )


class ExperimentPlan(StrictModel):
    version: Literal["1.0"] = "1.0"
    generation: RawGenerationPlan
    splits: SplitPolicy = Field(default_factory=SplitPolicy)
    analysis_profile_id: Identifier = DEFAULT_ANALYSIS_PROFILE
    training_runtime: TrainingRuntime = Field(default_factory=TrainingRuntime)
    inference_runtime: InferenceRuntime = Field(default_factory=InferenceRuntime)
    runs: Annotated[tuple[Trial, ...], Field(min_length=1, max_length=256)]

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        if len({trial.name for trial in self.runs}) != len(self.runs):
            raise ValueError("Experiment run names must be unique.")
        if self.analysis_profile_id not in TRAINING_PROFILES:
            raise ValueError("Unknown training analysis profile.")
        return self

    def generation_spec(self) -> GenerationSpec:
        identity = content_hash(
            [self.generation.model_dump(mode="json"), self.splits.model_dump(mode="json")]
        )
        return GenerationSpec(
            dataset_id=f"dataset-{identity}", plan=self.generation, splits=self.splits
        ).pin_versions()

    @classmethod
    def load(cls, path: Path, registry: ArchitectureRegistry) -> Self:
        raw = read_file(path, MAX_INPUT_BYTES)
        check_json(raw)
        plan = cls.model_validate_json(raw)
        runs = tuple(trial.resolve(registry) for trial in plan.runs)
        for architecture in sorted({trial.architecture_id for trial in runs}):
            for runtime in (plan.training_runtime, plan.inference_runtime):
                registry.load_backend_factory_on_worker(
                    architecture, runtime, worker_id=EXPERIMENT_OWNER
                )
        return plan.model_copy(update={"runs": runs})


def _environment(registry: ArchitectureRegistry, plan: ExperimentPlan) -> dict[str, JsonValue]:
    package = Path(__file__).resolve().parents[1]
    sources = {path.relative_to(package).as_posix(): digest(path) for path in package.rglob("*.py")}
    libraries: dict[str, JsonValue] = {}
    for name in ("numpy", "scipy", "scikit-learn", "torch"):
        try:
            libraries[name] = version(name)
        except PackageNotFoundError:
            # Backend discovery already checked dependencies needed for this particular plan.
            continue
    return {
        "regimex": __version__,
        "source_sha256": content_hash(sources),
        "python": platform.python_version(),
        "libraries": libraries,
        "contracts": {
            name: registry.get(name).worker_contract_sha256()
            for name in {run.architecture_id for run in plan.runs}
        },
    }


def _saved(root: Path, name: str) -> bytes:
    path = private_computation_file(root, name, directory="input")
    return read_file(path, MAX_INPUT_BYTES)


def _prepare(
    output: Path, plan: ExperimentPlan, registry: ArchitectureRegistry, *, resume: bool
) -> tuple[ExperimentData, str]:
    generation = plan.generation_spec()
    require_selection_population(generation)
    plan_bytes = json_bytes(plan.model_dump(mode="json"))
    environment = _environment(registry, plan)

    def record(data: ExperimentData) -> dict[str, JsonValue]:
        return {
            "generation": generation.model_dump(mode="json"),
            "environment": environment,
            "plan_sha256": content_hash(plan.model_dump(mode="json")),
            "dataset": data.dataset.content_sha256,
            "train": data.labels.content_sha256,
            "validation": data.validation.content_sha256,
        }

    if resume:
        if output.is_symlink() or not (output / "runs").is_dir() or (output / "runs").is_symlink():
            raise ValueError("Resume requires an existing experiment directory.")
        if _saved(output, "plan.json") != plan_bytes:
            raise ValueError("The plan differs from this experiment.")
        saved = _saved(output, "data.json")
        check_json(saved)
        data = ExperimentData.model_validate_json(saved)
        if _saved(output, "inputs.json") != json_bytes(record(data)):
            raise ValueError("The code, backend contract, environment or input data changed.")
    else:
        with output_directory(output) as stage:
            log.info("Generating %d experiments", plan.generation.experiment_count)
            data = ExperimentData.generate(stage, generation, plan.analysis_profile_id)
            (stage / "runs").mkdir()
            (stage / "plan.json").write_bytes(plan_bytes)
            (stage / "data.json").write_bytes(json_bytes(data.model_dump(mode="json")))
            (stage / "inputs.json").write_bytes(json_bytes(record(data)))
    return data, content_hash(record(data))


def _read_completed(
    root: Path,
    request: TrainingRequest,
    data: ExperimentData,
    registry: ArchitectureRegistry,
) -> CandidateTrainingResult:
    if root.is_symlink():
        raise ValueError("A completed run cannot be a symbolic link.")
    raw = _saved(root, "result.json")
    check_json(raw)
    result = CandidateTrainingResult.model_validate_json(raw)
    bundle = verify_model_bundle(
        root / "bundle",
        manifest_sha256=result.manifest_sha256,
        architecture_id=request.architecture_id,
        implementation_version=registry.get(request.architecture_id).implementation_version,
    )
    evidence = bundle.training
    if not (
        result.model_version_id == bundle.model_version_id == request.model_version_id
        and result.architecture_id == bundle.architecture_id == request.architecture_id
        and result.training_runtime == request.training_runtime
        and result.verification_runtime == request.verification_runtime
        and bundle.build_id == request.build_id
        and bundle.analysis_profile == request.analysis_profile_id
        and evidence.run_id == request.run_id
        and evidence.seeds == request.policy.seeds
        and evidence.dataset_sha256 == data.dataset.content_sha256 == result.dataset_sha256
        and evidence.labels == data.labels.identity()
        and evidence.validation_references == data.validation.identity()
        and result.validation_reference_sha256 == data.validation.content_sha256
        and evidence.validation_segment_macro_f1 == result.validation_segment_macro_f1
    ):
        raise ValueError("Completed run evidence differs from the requested experiment.")
    return result


class ExperimentSummary(StrictModel):
    selected: str
    runs: dict[str, CandidateTrainingResult]


def _completed_count(output: Path, plan: ExperimentPlan, *, finished: bool) -> int:
    # Publication is sequential and atomic. A gap means a completed run was lost,
    # not that a later candidate is safe to reuse after fitting an earlier one.
    completed = 0
    for index, trial in enumerate(plan.runs):
        dest = output / "runs" / trial.name
        if dest.exists() or dest.is_symlink():
            if completed != index:
                raise ValueError("An earlier run is missing from this experiment.")
            completed += 1
        elif finished:
            raise ValueError("A completed experiment is missing a run.")
    return completed


def run_experiment(path: Path, output: Path, *, resume: bool) -> ExperimentSummary:
    registry = ArchitectureRegistry.discover()
    plan = ExperimentPlan.load(path, registry)
    data, identity = _prepare(output, plan, registry, resume=resume)
    mixed = plan.generation.population == "exchange_and_drift"
    protocol = MIXED_SELECTION_PROTOCOL if mixed else None
    session = TrainingSession(
        data.catalog(output, plan.generation_spec()), registry=registry, selection_protocol=protocol
    )
    summary = output / "summary.json"
    finished = summary.exists() or summary.is_symlink()
    completed = _completed_count(output, plan, finished=finished)
    runs: dict[str, CandidateTrainingResult] = {}
    for index, trial in enumerate(plan.runs):
        assert trial.policy is not None
        name = trial.name
        version_id = f"{name}-{identity}"
        request = TrainingRequest(
            run_id=version_id,
            model_version_id=version_id,
            architecture_id=trial.architecture_id,
            parameters=trial.parameters,
            policy=trial.policy,
            training_runtime=plan.training_runtime,
            verification_runtime=plan.inference_runtime,
            analysis_profile_id=plan.analysis_profile_id,
            selection_protocol=protocol,
            build_id=f"experiment-{identity}",
        )
        dest = output / "runs" / name
        if index < completed:
            log.info("Verifying %s", name)
            runs[name] = _read_completed(dest, request, data, registry)
            continue
        log.info("Training %s (%s)", name, trial.architecture_id)
        with output_directory(dest) as stage:
            result = session.fit(request, stage / "bundle", worker_id=EXPERIMENT_OWNER)
            (stage / "result.json").write_bytes(json_bytes(result.model_dump(mode="json")))
        runs[name] = result
        register_completed_bundle(dest / "bundle", result.manifest_sha256)

    selected = max(runs, key=lambda name: runs[name].validation_segment_macro_f1)
    report = ExperimentSummary(selected=selected, runs=runs)
    encoded = json_bytes(report.model_dump(mode="json"))
    if not finished:
        write_new_file(summary, encoded)
    elif _saved(output, "summary.json") != encoded:
        raise ValueError("Saved experiment summary differs from its verified runs.")
    return report
