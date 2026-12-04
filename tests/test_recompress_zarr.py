"""Regression tests for copying masked volumes to fresh and existing stores."""

import sys
from pathlib import Path

import numpy as np
import pytest

zarr = pytest.importorskip("zarr", minversion="3.2")
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync
from zarr.storage import MemoryStore

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from recompress_zarr import copy_blocks, stored_block_indices


def make_source(separator="/"):
    return zarr.create_array(
        store=MemoryStore(), name="nested/volume", zarr_format=2, dtype="uint8",
        shape=(13, 7, 5), chunks=(4, 4, 4), fill_value=7,
        chunk_key_encoding={"name": "v2", "separator": separator},
    )


def make_target(source, *, shards=None, fill=7):
    return zarr.create_array(
        store=MemoryStore(), zarr_format=3, dtype=source.dtype, shape=source.shape,
        chunks=source.chunks, shards=shards, fill_value=fill,
    )


@pytest.mark.parametrize("shards", [None, (8, 8, 8)])
def test_sparse_copy(shards):
    source = make_source()
    source[0, 0, 0] = 1
    source[4, 4, 0] = 2
    source[-1, -1, -1] = 3
    for key in ("0/0/sidecar", "0/01/1", "0/1/99"):
        sync(source.store.set(f"{source.path}/{key}", default_buffer_prototype().buffer.from_bytes(b"x")))

    target = make_target(source, shards=shards)
    expected = [(0, 0, 0), (1, 0, 0)] if shards else [(0, 0, 0), (1, 1, 0), (3, 1, 1)]
    assert list(stored_block_indices(source, shards or target.chunks)) == expected
    copy_blocks(source, target, workers=3, fresh_target=True)
    np.testing.assert_array_equal(target[:], source[:])


def test_entirely_empty_array():
    source = make_source()
    target = make_target(source)
    copy_blocks(source, target, workers=2, fresh_target=True)
    assert target.nchunks_initialized == 0
    np.testing.assert_array_equal(target[:], source[:])


@pytest.mark.parametrize("separator,fresh,fill", [(".", True, 7), ("/", False, 7), ("/", True, 0)])
def test_dense_fallback(separator, fresh, fill):
    source = make_source(separator)
    source[0, 0, 0] = 1
    target = make_target(source, fill=fill)
    if not fresh:
        target[-1, -1, -1] = 9
    copy_blocks(source, target, workers=2, fresh_target=fresh)
    np.testing.assert_array_equal(target[:], source[:])
