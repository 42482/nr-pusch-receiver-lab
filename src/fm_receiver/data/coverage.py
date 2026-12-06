"""Check the persisted coordinates of a coordinate-preserving v2 testset."""

from collections import defaultdict

from .datasets import testset_coordinates
from .shards import select_points
from ..config.loader import parse_evaluation
from ..config.schema import TestsetConfig


def testset_coverage(manifest):
    identity, settings = manifest["identity"], manifest["testset"]
    options = TestsetConfig(**(settings | {"evaluation": parse_evaluation(settings["evaluation"])})).validate()
    coordinates = testset_coordinates(options)
    points = [(point["channel"], point["snr_db"]) for point in manifest["points"]]
    diagnostic = manifest.get("diagnostic", False)
    frames = identity.get("frame_limit", options.frames_per_point)
    if (manifest.get("layout_version") != 2 or identity.get("kind") != "test"
            or identity.get("testset") != settings or identity.get("frames") != manifest["frames"]
            or bool(identity.get("diagnostic")) != diagnostic or (manifest.get("formal") is False) != diagnostic
            or (identity.get("formal") is False) != diagnostic
            or type(frames) is not int or not 0 < frames <= options.frames_per_point
            or not diagnostic and ("frame_limit" in identity or tuple(points) != tuple(coordinates))
            or tuple(points) != select_points(coordinates, points) or identity["points"] != [list(p) for p in points]):
        raise ValueError("Dataset test coverage differs from its generation identity")
    groups = defaultdict(list)
    for shard in manifest["shards"]:
        groups[shard["channel"], shard["snr_db"]].append(shard)
    if list(groups) != points:
        raise ValueError("Dataset test shard point order differs")
    if len({entry["observations"] for entry in manifest["shards"]}) != len(manifest["shards"]):
        raise ValueError("Dataset has repeated observation shards")
    coverage = []
    for point, record in zip(points, manifest["points"], strict=True):
        index, seed = coordinates[point]
        first = index * options.frames_per_point
        if (type(record.get("seed")) is not int or record["seed"] != seed
                or type(record.get("first_frame_id")) is not int or record["first_frame_id"] != first
                or sum(shard["frames"] for shard in groups[point]) != frames):
            raise ValueError(f"Dataset seed or frame coverage differs at {point}")
        coverage.append(record | {"frames": frames})
    return coverage, groups
