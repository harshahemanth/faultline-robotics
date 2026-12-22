"""Keep the image and robot inputs that generated each SmolVLA action chunk."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from cameras import CAMS, fingerprint, present

from faultline_robotics.libero import rescore

CHUNK = 10
RGB = (256, 256, 3)
SCHEMA = pa.schema(
    [
        ("control", pa.int64()),
        ("robot_state", pa.list_(pa.float32(), 8)),
        ("camera1_rgb", pa.binary(256 * 256 * 3)),
        ("camera2_rgb", pa.binary(256 * 256 * 3)),
    ]
)


def _episode(case):
    path = case / "episode"
    report = rescore(path)
    info = json.loads((path / "libero.json").read_text())["run"]
    if report.issues or info.get("n_action_steps") != CHUNK:
        raise ValueError("Expected a complete SmolVLA episode with ten-action chunks")
    return info, report.controls


def archive(case: Path):
    """Pack each prediction input from synchronized canonical frames and control states."""
    from PIL import Image

    info, controls = _episode(case)
    frames = case / "frames"
    records = [json.loads(line) for line in (frames / "states.jsonl").read_text().splitlines()]
    if [r["step"] for r in records] != list(range(controls + 1)):
        raise ValueError("Missing, reordered or extra robot observations")
    states = np.asarray([r["state"] for r in records], dtype="<f4")
    if states.shape != (controls + 1, 8) or not np.isfinite(states).all():
        raise ValueError("Expected eight finite values per control boundary")
    rows = []
    for i in range(0, controls, CHUNK):
        with Image.open(frames / f"{i:03d}.png") as source:
            if source.mode != "RGB" or source.size != (512, 256):
                raise ValueError(f"Unexpected camera layout at control {i}")
            pixels = np.asarray(source)
        original = {
            "observation.state": states[i],
            CAMS[0]: pixels[:, :256],
            CAMS[1]: pixels[:, 256:],
        }
        if i == 0 and fingerprint(original) != info["initial_observation_sha256"]:
            raise ValueError("Unexpected first observation")
        submitted = present(original, info["camera_condition"])
        rows.append(
            {
                "control": i,
                "robot_state": states[i],
                "camera1_rgb": submitted[CAMS[0]].tobytes(),
                "camera2_rgb": submitted[CAMS[1]].tobytes(),
            }
        )
    with (case / "decisions.parquet").open("xb") as file:
        pq.write_table(
            pa.Table.from_pylist(rows, schema=SCHEMA),
            file,
            compression="zstd",
            compression_level=12,
            data_page_size=1 << 24,
            use_dictionary=False,
            write_statistics=False,
        )


def decisions(case: Path):
    """Yield (first control, number of commands used, policy inputs) in prediction order."""
    info, controls = _episode(case)
    table = pq.ParquetFile(case / "decisions.parquet").read()
    if (
        not table.schema.equals(SCHEMA)
        or any(column.null_count for column in table.columns)
        or table["control"].to_pylist() != list(range(0, controls, CHUNK))
    ):
        raise ValueError("Invalid prediction table or missing decision")
    for row in table.to_pylist():
        i = row["control"]
        obs = {"observation.state": np.asarray(row["robot_state"], dtype="<f4")}
        for k, name in enumerate(CAMS, 1):
            obs[name] = np.frombuffer(row[f"camera{k}_rgb"], dtype=np.uint8).reshape(RGB).copy()
        original = present(obs, info["camera_condition"])
        if i == 0 and fingerprint(original) != info["initial_observation_sha256"]:
            raise ValueError("Unexpected first policy input")
        yield i, min(CHUNK, controls - i), obs
