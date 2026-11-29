"""Fit the frozen synthetic drift label teacher or label a completed export with it."""

import argparse
import hashlib
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import latent_direction_training as latent
import numpy as np
from scipy.ndimage import median_filter

from regimex.contracts import Observation
from regimex.directions import DECODER_VERSION, DIRECTION_NAMES, AnalysisConfig, observation_blocks
from regimex.exports import load_export_v2
from regimex.observation_availability import known_no_executions
from regimex.segmentation import _log_prices, decode
from regimex.storage import digest, json_bytes, output_directory, write_json, write_new_file

POLICY = "synthetic-drift-teacher/1.0"
PROFILE = AnalysisConfig(version="2.2")
FIRST_SEED = 2_992_000_000
PATHS = 768
LENGTHS = (256, 512, 1024)
RADII = (4, 8, 16, 32, 64)
MAX_DEPTH = 16
MEMBERS = ("offsets", "feature", "threshold", "left", "right", "probability")
# SHA-256 of the six binary NPY member digests in this order, independent of ZIP compression.
ARRAYS_SHA256 = "c1072dc9d824f50a292df5d3ab9f8c49c724f625824ef2179fb068f318a9e464"
MAX_ARCHIVE_BYTES = 2 * 1024**2


def block_features(rows: tuple[Observation, ...]) -> np.ndarray:
    """Fit centered lines at five scales using elapsed grid steps between executions."""
    values = _log_prices(rows, PROFILE)
    index = np.arange(len(rows))
    known = np.flatnonzero(np.isfinite(values))
    trades = np.array([i for i in known if not known_no_executions(rows[i])], dtype=np.int64)
    support = trades if len(trades) >= 2 else known
    price = np.interp(index, support, values[support])
    innovation = np.diff(values[support]) / np.sqrt(np.maximum(1, np.diff(support)))
    noise = max(1e-5, np.quantile(np.abs(innovation), 0.75)) if len(innovation) else 1e-5

    # Bound isolated price-level changes in the second set of line fits.
    differences = np.diff(median_filter(price, size=3, mode="nearest"), prepend=price[0])
    cap = max(0.0004, 6 * noise)
    clipped = np.cumsum(np.clip(differences, -cap, cap))
    columns = []
    for series in (price, clipped):
        prefix = np.r_[0.0, np.cumsum(series)]
        time_product = np.r_[0.0, np.cumsum(index * series)]
        squared = np.r_[0.0, np.cumsum(series * series)]
        for radius in RADII:
            left = np.maximum(index - radius, 0)
            end = np.minimum(index + radius + 1, len(rows))
            size = end - left
            center = (end - 1 + left) / 2
            total = prefix[end] - prefix[left]
            covariance = time_product[end] - time_product[left] - center * total
            time_ss = size * (size * size - 1.0) / 12
            slope = np.divide(covariance, time_ss, out=np.zeros(len(rows)), where=time_ss > 0)
            price_ss = np.maximum(0.0, squared[end] - squared[left] - total * total / size)
            residual = np.sqrt(np.maximum(0.0, price_ss - slope * covariance) / size)
            columns.extend((slope * 1000, slope * size / np.maximum(0.00004, residual)))
            if series is clipped:
                columns.append(residual * 100)
    present = np.zeros(len(rows))
    present[support] = 1
    counts = np.r_[0.0, np.cumsum(present)]
    left, end = np.maximum(index - 16, 0), np.minimum(len(rows), index + 17)
    columns.extend(((counts[end] - counts[left]) / (end - left), np.full(len(rows), 100 * noise)))
    return np.column_stack(columns).astype(np.float32)


def load_weights(path: Path) -> tuple[dict[str, np.ndarray], str]:
    """Authenticate the fitted NPY files before interpreting their headers or tree indices."""
    with path.open("rb") as stream:
        encoded = stream.read(MAX_ARCHIVE_BYTES + 1)
    if len(encoded) > MAX_ARCHIVE_BYTES:
        raise ValueError("Teacher archive exceeds size limit")
    with ZipFile(BytesIO(encoded)) as archive:
        members = archive.infolist()
        if (
            sorted(m.filename for m in members) != sorted(f"{name}.npy" for name in MEMBERS)
            or any(m.compress_type not in (ZIP_DEFLATED, ZIP_STORED) for m in members)
            or sum(m.file_size for m in members) > MAX_ARCHIVE_BYTES
        ):
            raise ValueError("Unexpected teacher archive layout")
        parts = []
        for name in MEMBERS:
            with archive.open(f"{name}.npy") as member:
                parts.append(member.read(MAX_ARCHIVE_BYTES + 1))
    checksum = hashlib.sha256(b"".join(hashlib.sha256(p).digest() for p in parts)).hexdigest()
    if checksum != ARRAYS_SHA256:
        raise ValueError("Teacher weights differ from the frozen numeric arrays")
    arrays = {
        name: np.load(BytesIO(p), allow_pickle=False)
        for name, p in zip(MEMBERS, parts, strict=True)
    }
    return arrays, hashlib.sha256(encoded).hexdigest()


def tree_probabilities(features: np.ndarray, arrays: dict[str, np.ndarray]) -> np.ndarray:
    roots = arrays["offsets"][:-1]
    nodes = np.broadcast_to(roots, (len(features), len(roots))).copy()
    for _ in range(MAX_DEPTH):
        rows, trees = np.nonzero(arrays["feature"][nodes] >= 0)
        if not len(rows):
            break
        current = nodes[rows, trees]
        go_left = features[rows, arrays["feature"][current]] <= arrays["threshold"][current]
        nodes[rows, trees] = np.where(go_left, arrays["left"][current], arrays["right"][current])
    if np.any(arrays["feature"][nodes] >= 0):
        raise ValueError("Teacher traversal exceeded the frozen tree depth")
    return arrays["probability"][nodes].mean(axis=1)


def probabilities(rows: tuple[Observation, ...], arrays: dict[str, np.ndarray]):
    """Return step probabilities and the mask of availability on the unmodified observations."""
    scores = np.full((len(rows), len(DIRECTION_NAMES)), 1 / len(DIRECTION_NAMES))
    eligible = np.zeros(len(rows), dtype=bool)
    for start, stop, status in observation_blocks(rows, PROFILE):
        if status == "observed":
            scores[start:stop] = tree_probabilities(block_features(rows[start:stop]), arrays)
            eligible[start:stop] = True
    return scores, eligible


def fit(folder: Path) -> None:
    from sklearn.ensemble import ExtraTreesClassifier

    features, targets = [], []
    for i in range(PATHS):
        _, _, rows, labels = latent.generate(FIRST_SEED + i, LENGTHS[i % len(LENGTHS)], PROFILE)
        for start, stop, status in observation_blocks(rows, PROFILE):
            if status == "observed":
                target = labels[start:stop]
                selected = np.flatnonzero(target >= 0)[i % 4 :: 4]
                features.append(block_features(rows[start:stop])[selected])
                targets.append(target[selected])
    x, y = np.concatenate(features), np.concatenate(targets)
    forest = ExtraTreesClassifier(
        n_estimators=28,
        max_depth=MAX_DEPTH,
        min_samples_leaf=12,
        class_weight="balanced",
        random_state=9227,
        n_jobs=1,
    ).fit(x, y)
    if DIRECTION_NAMES != ("sideways", "growth", "decline") or tuple(forest.classes_) != (0, 1, 2):
        raise ValueError("Teacher targets must use the frozen class order")
    trees = [estimator.tree_ for estimator in forest.estimators_]
    offsets = np.r_[0, np.cumsum([tree.node_count for tree in trees])]
    with output_directory(folder) as stage:
        path = stage / "teacher.npz"
        np.savez_compressed(
            path,
            offsets=offsets,
            feature=np.concatenate([t.feature for t in trees]).astype(np.int16),
            threshold=np.concatenate([t.threshold for t in trees]),
            left=np.concatenate(
                [t.children_left + i for t, i in zip(trees, offsets[:-1], strict=True)]
            ),
            right=np.concatenate(
                [t.children_right + i for t, i in zip(trees, offsets[:-1], strict=True)]
            ),
            probability=np.concatenate([t.value[:, 0, :] for t in trees]),
        )
        arrays, sha256 = load_weights(path)
        np.testing.assert_allclose(
            tree_probabilities(x[:1024], arrays),
            forest.predict_proba(x[:1024]),
            rtol=1e-13,
            atol=1e-15,
        )
        write_json(
            stage / "fit.json",
            {
                "policy": POLICY,
                "class_names": DIRECTION_NAMES,
                "profile": PROFILE.model_dump(),
                "weights_sha256": sha256,
                "arrays_sha256": ARRAYS_SHA256,
                "first_seed": FIRST_SEED,
                "paths": PATHS,
                "lengths": LENGTHS,
                "sampled_step_counts": np.bincount(y).tolist(),
                "generator": latent.SOURCE_ID,
                "generator_sha256": digest(Path(latent.__file__)),
                "recipe_sha256": digest(Path(__file__)),
                "estimator": forest.get_params(),
                "versions": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
            },
        )


def apply(weights: Path, source: Path, destination: Path) -> None:
    if DIRECTION_NAMES != ("sideways", "growth", "decline"):
        raise ValueError("Decoder class order differs from the teacher")
    arrays, sha256 = load_weights(weights)
    export = load_export_v2(source)
    intervals = []
    for instrument in export.instruments:
        rows = tuple(r for r in export.observations if r.instrument_id == instrument.instrument_id)
        scores, _ = probabilities(rows, arrays)
        intervals.extend(item.model_dump(mode="json") for item in decode(scores, rows, PROFILE))
    write_new_file(
        destination,
        json_bytes(
            {
                "reference_kind": "experimental_automatic",
                "policy": POLICY,
                "weights_sha256": sha256,
                "arrays_sha256": ARRAYS_SHA256,
                "class_names": DIRECTION_NAMES,
                "decoder": DECODER_VERSION,
                "profile": PROFILE.model_dump(),
                "export_sha256": export.content_sha256,
                "time_grid": export.time_grid.model_dump(mode="json"),
                "intervals": intervals,
            }
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    training = modes.add_parser("fit", help="Reproduce the synthetic fit in a new directory")
    training.add_argument("directory", type=Path)
    labeling = modes.add_parser(
        "apply", help="Write experimental direction intervals for one export"
    )
    labeling.add_argument("weights", type=Path)
    labeling.add_argument("export", type=Path)
    labeling.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "fit":
        fit(args.directory)
    else:
        apply(args.weights, args.export, args.output)
