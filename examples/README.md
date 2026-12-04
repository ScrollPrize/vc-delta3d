# Zarr recompression example

Install VC-Delta3D with the dependencies needed for S3-backed Zarr stores:

```sh
python -m pip install 'vc-delta3d[examples]'
```

From a repository checkout, use `python -m pip install -e '.[examples]'`
instead.

The example reads the public PHercParis4 multiscale group with anonymous S3
access and writes a new Zarr group (v2 by default) whose arrays use `Delta3D` compression.
The output may be a local directory or an S3 URL for which your normal AWS
credential chain has write permission.

Try the smallest resolution level first:

```sh
python examples/recompress_zarr.py ./PHercParis4-delta3d.zarr
```

Level `5` is selected by default. For a slash-separated Zarr v2 source with
a listable store, the copy lists the stored chunks in each Z slab. Missing
chunks already have the source fill value in the new array. With sharded
output, each shard containing source data is copied once.

Recompress every pyramid level to S3:

```sh
python examples/recompress_zarr.py \
  s3://my-output-bucket/PHercParis4-delta3d.zarr \
  --levels 0 1 2 3 4 5
```

The source contains levels `0` through `5`, totaling roughly 92.6 TB of raw
voxels. Copying every level is a substantial data-transfer and compute job;
the `--levels 5` run is about 2.5 GB before compression and is a useful check
of permissions, throughput, and the resulting codec metadata. The command
refuses to replace an existing output unless `--overwrite` is supplied.

Add `--zarr-format 3` to write Zarr v3, and `--shards Z Y X` (a multiple of
the source chunk shape, for example `--shards 1024 1024 1024`) to shard it. The
source chunks become the inner chunks. A sharded copy writes one whole shard
per task, so each worker holds one shard in memory.

By default the copy is lossless (`--quant 1`) and uses eight concurrent chunk
transfers. `--quant 3` enables bounded-error quantization with a maximum error
of one intensity unit; `--workers` controls transfer concurrency.

After recompression, the script reports the logical starting size, actual
stored output size, compression ratio, codec encode/decode speed, and the
end-to-end copy throughput. Codec speed is measured from 128 evenly distributed
chunks per level by default, avoiding an expensive second read of the complete
92.6 TB pyramid. Change the sample size with `--benchmark-chunks`; use
`--benchmark-chunks 0` to skip the codec-only speed measurement.
