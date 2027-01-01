import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")

EXAMPLES_PATH = Path(__file__).resolve().parents[1] / "examples" / "recompress_zarr.py"


def _load_example():
    spec = importlib.util.spec_from_file_location("recompress_zarr", EXAMPLES_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


recompress_zarr = _load_example()


def _make_source(root: Path, arrays: dict[str, tuple[np.ndarray, tuple[int, int, int]]]) -> Path:
    source_path = root / "source.zarr"
    group = zarr.open_group(source_path, mode="w", zarr_format=3)
    for name, (data, chunks) in arrays.items():
        array = group.create_array(name, shape=data.shape, chunks=chunks, dtype=data.dtype, fill_value=0)
        array[...] = data
    group.attrs["multiscales"] = [
        {"datasets": [{"path": name} for name in arrays]}
    ]
    return source_path


def _volume(shape: tuple[int, int, int], dtype=np.uint8) -> np.ndarray:
    count = int(np.prod(shape))
    return (np.arange(count, dtype=np.int64) % 251).astype(dtype).reshape(shape)


def _patch_open_group(monkeypatch, source_path: Path, output_path: Path) -> list[tuple[object, str]]:
    calls: list[tuple[object, str]] = []
    real_open_group = zarr.open_group

    def fake_open_group(store, *args, **kwargs):
        mode = kwargs.get("mode", args[0] if args else None)
        calls.append((store, mode))
        if store == recompress_zarr.SOURCE_URL:
            local_kwargs = {k: v for k, v in kwargs.items() if k != "storage_options"}
            return real_open_group(source_path, *args, **local_kwargs)
        assert store != str(output_path) or kwargs.get("zarr_format") in (2, 3)
        return real_open_group(store, *args, **kwargs)

    monkeypatch.setattr(zarr, "open_group", fake_open_group)
    return calls


def test_invalid_shards_with_overwrite_preserves_existing_output(tmp_path, monkeypatch):
    source_path = _make_source(tmp_path, {"5": (_volume((16, 16, 16)), (8, 8, 8))})
    output_path = tmp_path / "output.zarr"
    output_path.mkdir()
    sentinel = output_path / "keep.txt"
    sentinel.write_text("existing data", encoding="utf-8")
    nested = output_path / "nested"
    nested.mkdir()
    nested_file = nested / "state.bin"
    nested_file.write_bytes(b"\x01\x02\x03")

    calls = _patch_open_group(monkeypatch, source_path, output_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "recompress_zarr.py",
            str(output_path),
            "--levels",
            "5",
            "--zarr-format",
            "3",
            "--shards",
            "12",
            "8",
            "8",
            "--overwrite",
            "--benchmark-chunks",
            "0",
        ],
    )

    with pytest.raises(ValueError, match="not divisible"):
        recompress_zarr.main()

    assert sentinel.read_text(encoding="utf-8") == "existing data"
    assert nested_file.read_bytes() == b"\x01\x02\x03"
    assert sorted(p.name for p in output_path.iterdir()) == ["keep.txt", "nested"]
    assert all(store != str(output_path) for store, _ in calls)


def test_invalid_shards_without_overwrite_leaves_no_output_dir(tmp_path, monkeypatch):
    source_path = _make_source(tmp_path, {"5": (_volume((16, 16, 16)), (8, 8, 8))})
    output_path = tmp_path / "new-output.zarr"

    calls = _patch_open_group(monkeypatch, source_path, output_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "recompress_zarr.py",
            str(output_path),
            "--levels",
            "5",
            "--zarr-format",
            "3",
            "--shards",
            "12",
            "8",
            "8",
            "--benchmark-chunks",
            "0",
        ],
    )

    with pytest.raises(ValueError, match="not divisible"):
        recompress_zarr.main()

    assert not output_path.exists()
    assert all(store != str(output_path) for store, _ in calls)


@pytest.mark.parametrize(
    ("bad_shards", "match"),
    [
        (["0", "8", "8"], "positive or -1"),
        (["-2", "8", "8"], "positive or -1"),
    ],
)
def test_non_positive_shards_fail_before_opening_output(tmp_path, monkeypatch, bad_shards, match):
    source_path = _make_source(tmp_path, {"5": (_volume((16, 16, 16)), (8, 8, 8))})
    output_path = tmp_path / "output.zarr"

    calls = _patch_open_group(monkeypatch, source_path, output_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "recompress_zarr.py",
            str(output_path),
            "--levels",
            "5",
            "--zarr-format",
            "3",
            "--shards",
            *bad_shards,
            "--benchmark-chunks",
            "0",
        ],
    )

    with pytest.raises(ValueError, match=match):
        recompress_zarr.main()

    assert not output_path.exists()
    assert all(store != str(output_path) for store, _ in calls)


@pytest.mark.parametrize(
    ("levels", "expected"),
    [
        (["5", "5"], "5"),
        (["5", "4", "5", "4", "5"], "5, 4"),
    ],
)
def test_duplicate_levels_fail_before_opening_source_or_target(tmp_path, monkeypatch, levels, expected):
    source_path = _make_source(
        tmp_path,
        {
            "4": (_volume((16, 16, 16)), (8, 8, 8)),
            "5": (_volume((16, 16, 16)), (8, 8, 8)),
        },
    )
    output_path = tmp_path / "output.zarr"
    output_path.mkdir()
    sentinel = output_path / "keep.txt"
    sentinel.write_text("existing data", encoding="utf-8")

    calls = _patch_open_group(monkeypatch, source_path, output_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "recompress_zarr.py",
            str(output_path),
            "--levels",
            *levels,
            "--overwrite",
            "--benchmark-chunks",
            "0",
        ],
    )

    with pytest.raises(SystemExit, match=f"duplicate --levels: {expected}$"):
        recompress_zarr.main()

    assert calls == []
    assert sentinel.read_text(encoding="utf-8") == "existing data"
    assert sorted(p.name for p in output_path.iterdir()) == ["keep.txt"]


def test_preflight_checks_all_levels_before_overwrite(tmp_path, monkeypatch):
    source_path = _make_source(
        tmp_path,
        {
            "0": (_volume((16, 16, 16)), (8, 8, 8)),
            "1": (_volume((24, 16, 16)), (12, 8, 8)),
        },
    )
    output_path = tmp_path / "output.zarr"
    output_path.mkdir()
    sentinel = output_path / "keep.txt"
    sentinel.write_text("existing data", encoding="utf-8")

    calls = _patch_open_group(monkeypatch, source_path, output_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "recompress_zarr.py",
            str(output_path),
            "--levels",
            "0",
            "1",
            "--zarr-format",
            "3",
            "--shards",
            "16",
            "16",
            "16",
            "--overwrite",
            "--benchmark-chunks",
            "0",
        ],
    )

    with pytest.raises(ValueError, match="not divisible"):
        recompress_zarr.main()

    assert sentinel.read_text(encoding="utf-8") == "existing data"
    assert sorted(p.name for p in output_path.iterdir()) == ["keep.txt"]
    assert all(store != str(output_path) for store, _ in calls)


def test_invalid_dtype_fails_before_opening_output(tmp_path, monkeypatch):
    source_path = _make_source(
        tmp_path,
        {"0": (np.zeros((8, 8, 8), dtype=np.float32), (8, 8, 8))},
    )
    output_path = tmp_path / "output.zarr"

    calls = _patch_open_group(monkeypatch, source_path, output_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "recompress_zarr.py",
            str(output_path),
            "--levels",
            "0",
            "--zarr-format",
            "3",
            "--benchmark-chunks",
            "0",
        ],
    )

    with pytest.raises(TypeError, match="uint8 or uint16"):
        recompress_zarr.main()

    assert not output_path.exists()
    assert all(store != str(output_path) for store, _ in calls)


def test_valid_sharded_v3_recompress_end_to_end(tmp_path, monkeypatch):
    data = _volume((32, 32, 32))
    source_path = _make_source(
        tmp_path,
        {
            "0": (data, (8, 8, 8)),
            "1": (_volume((16, 16, 16)), (8, 8, 8)),
        },
    )
    output_path = tmp_path / "output.zarr"

    _patch_open_group(monkeypatch, source_path, output_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "recompress_zarr.py",
            str(output_path),
            "--levels",
            "0",
            "--zarr-format",
            "3",
            "--shards",
            "16",
            "16",
            "16",
            "--benchmark-chunks",
            "2",
            "--workers",
            "2",
        ],
    )

    recompress_zarr.main()

    target = zarr.open_consolidated(output_path, mode="r")
    assert sorted(target.array_keys()) == ["0"]
    assert target["0"].chunks == (8, 8, 8)
    assert target["0"].shards == (16, 16, 16)
    np.testing.assert_array_equal(target["0"][...], data)

    root_meta = json.loads((output_path / "zarr.json").read_text(encoding="utf-8"))
    assert "consolidated_metadata" in root_meta
    assert list(root_meta["consolidated_metadata"]["metadata"]) == ["0"]
    assert [d["path"] for d in root_meta["attributes"]["multiscales"][0]["datasets"]] == ["0"]

    level_meta = json.loads((output_path / "0" / "zarr.json").read_text(encoding="utf-8"))
    (sharding,) = level_meta["codecs"]
    assert sharding["name"] == "sharding_indexed"
    assert sharding["configuration"]["codecs"][1]["name"] == "vc-delta3d"


def test_negative_one_shard_axis_is_preserved(tmp_path, monkeypatch):
    data = _volume((16, 16, 16))
    source_path = _make_source(tmp_path, {"5": (data, (8, 8, 8))})
    output_path = tmp_path / "output.zarr"

    _patch_open_group(monkeypatch, source_path, output_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "recompress_zarr.py",
            str(output_path),
            "--levels",
            "5",
            "--zarr-format",
            "3",
            "--shards",
            "-1",
            "8",
            "8",
            "--benchmark-chunks",
            "0",
        ],
    )

    recompress_zarr.main()

    target = zarr.open_consolidated(output_path, mode="r")
    assert target["5"].chunks == (8, 8, 8)
    assert target["5"].shards == (16, 8, 8)
    np.testing.assert_array_equal(target["5"][...], data)
