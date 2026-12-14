# Rectangular preset frames

All seven presets (`faster`, `fast`, `balanced`, `small`, `medium`, `slow`,
`slower`) can encode a rectangular uint8 field directly. This removes the
previous encoder restriction to cubic leaves. Odd shapes use the NGI2 index
with padded NCF1 leaves, not a surface-specific codec or preset.

## API and format

No public signature, option, struct layout or Zarr configuration changes.
NGI2 extends the container; NCF1 and NGI1 are unchanged. Shapes remain
**Z, Y, X** in the public APIs, and always describe logical data.
Logical dimensions may be any positive sizes within the API's integer and
buffer-size limits, including sizes below 32. They need not be powers of two,
equal to one another, or multiples of 32. Only internal coded leaves have
the alignment and geometry restrictions below.

| Input / operation | Output |
|---|---|
| Scalar uint8, quantization 1, supported aligned rectangular shape | One NCF1 frame |
| Explicit indexed encoding or multi-channel input, aligned | NGI1 with rectangular NCF1 leaves |
| Aligned shape exceeding a leaf limit | NGI1 with spatial subdivision |
| Odd/non-32-aligned dimensions or partition cuts | NGI2 with padded NCF1 leaves |
| 16-bit input, quantization > 1, or `delta` | Existing D3D1 path |

A leaf's coding shape has positive dimensions divisible by 32, **X <= 1024** and
**Y * Z <= 65536**. These are existing decoder limits, not a new restriction.
Power-of-two dimensions are not required; e.g. ZYX `(32,64,96)` is supported.
Odd logical extents round up to 32 for coding. NGI2 stores logical extents,
NCF1 stores padded extents, and decode crops automatically. See FORMAT.md §2.6.

For example, the existing C call is sufficient:

```c
vc_encode_options options = vc_default_options();
options.shape[0] = 32;   /* Z */
options.shape[1] = 128;  /* Y */
options.shape[2] = 128;  /* X */
uint8_t *frame = NULL;
size_t frame_bytes = 0;
int ok = vc_compress(voxels, 32u * 128 * 128, &options, &frame, &frame_bytes);
/* On success, frame is NCF1; release it with vc_free(frame). */
```

The equivalent C++ and Python calls already accept independent dimensions.
NGI1 already records rectangular leaf geometry and byte ranges; independent
leaf reads, channel repeats and explicit partition plans work unchanged.
Embedding still omits the leaf's four-byte NCF1 magic, as before.

**Observable policy change:** a rectangle no longer necessarily produces an
NGI1 index or the same number of leaves. Use the normal decompressor for either
format. If an index or a particular subdivision is required, request it through
`vc_indexed_encode`, `compressIndexed` or Python's `compress_indexed`.
Existing main decoders can read the aligned frames; NGI2 needs a new reader.
Rebuilding enables the geometry acceleration. Cube encodings remain
byte-identical in the tested corpus.

## Implementation

Preset screening, fitting and frame assembly use independent XYZ dimensions,
without changing each preset's fitting budget or prediction arithmetic.
Geometry is scoped per thread. The dispatch hierarchy is:

1. The original exact 32/64/128/256 cube specializations.
2. Square XY at those four sizes with runtime Z.
3. Runtime rectangular geometry with fixed-size SIMD work tiles.

These are eight instantiations of shared kernel source, not eight separately
maintained implementations. Work tiles share causal history and do **not**
split the frame or add headers. AVX2, AVX-512 and NEON retain their separate
instruction implementations and safe fallback paths.

## Measurements

Single-core native timings, complete framed bytes. Rates below are MiB/s,
computed as total useful input bytes divided by summed per-input median times.

The initial end-to-end experiment used 16 ink-volume tiles (four each from
PHerc0800, PHerc1447, PHerc0814 and PHerc0211), X=Y=128, source depth 28 or 31.
Both implementations received identical buffers padded to depth 32. Useful-byte
rates exclude padding. GCC 11.4 Release, AMD EPYC 7J13 / AVX2, pinned core;
three interleaved rounds, one encode and 15 warm decodes per job. File I/O,
padding and validation are outside the timer. Main is revision `e7c46b0`.

| Preset | Main size % | Rectangle size % | Main encode | Rectangle encode | Main decode | Rectangle decode |
|---|---:|---:|---:|---:|---:|---:|
| faster | 29.9685 | 23.8182 | 4.51 | 11.96 | 107.33 | 143.97 |
| fast | 29.9685 | 23.6780 | 4.41 | 11.48 | 107.48 | 140.29 |
| balanced | 29.9685 | 23.4987 | 4.38 | 10.07 | 107.55 | 136.67 |
| small | 26.4293 | 23.2790 | 2.60 | 4.02 | 79.08 | 133.77 |
| medium | 38.4279 | 23.8169 | 1.65 | 4.18 | 90.72 | 140.74 |
| slow | 25.3014 | 23.6119 | 0.12 | 0.82 | 86.97 | 142.42 |
| slower | 25.3071 | 23.3320 | 0.11 | 0.76 | 80.78 | 127.73 |

This table measured the earlier 16-XY-specialization prototype. The retained
square-XY kernel is identical; the final hybrid reduces specialization coverage
for other rectangles. Its separate comparison against that prototype used 31
alternating paired decodes per input, with output verification on every call:

| Corpus | Cases | EPYC 7J13 decode change | Core Ultra 7 258V decode change |
|---|---:|---:|---:|
| Rectangular CT crops | 144 | -1.51% | +0.69% |
| Surface slabs, all presets | 112 | +0.34% | +0.13% |
| 128-cube CT controls, all presets | 112 | -0.23% | +0.20% |

The 144 crops are four CT-L0 and four CT-L1 chunks, six crop orientations,
and three presets (fast/medium/slower). Another 48 larger-width stress frames
were checked but excluded from the real-crop aggregate. Both hosts ran AVX2;
the Intel build used GCC 16.2.1. Machines were shared; paired comparisons reduce
but do not eliminate contention effects. Sub-percent differences are not
claimed as speed improvements. Narrow-X crops have a real tradeoff: the
32x128x128 XYZ case lost 7.22% on EPYC and 1.98% on Intel versus full XY
specialization. Square-XY slabs and cubes remain near parity.

Across EPYC inputs, paired speed ratios (hybrid / full XY) were:

| Corpus | Mean | Median | Min | Max |
|---|---:|---:|---:|---:|
| Rectangular CT | 0.98720 | 0.99993 | 0.90635 | 1.03490 |
| Surface slabs | 1.00455 | 1.00440 | 0.99154 | 1.01285 |
| Cubes | 0.99778 | 0.99817 | 0.98037 | 1.01049 |

The shared-library file shrank from 3,207,568 to 1,519,800 bytes in the EPYC
build (52.6%). This is a code-size tradeoff, not a compressed-data saving.
The final cleanup produces byte-identical NG object files to the measured
hybrid build, including the eight specialized kernels.
A fresh 192-case, 31-repeat paired check measured 107.516 versus 107.501 MiB/s
before/after cleanup (-0.014%); mean/median/min/max per-input paired speed
ratios were 1.00058 / 1.00073 / 0.98979 / 1.01588. All decoded bytes matched.

### Automatic odd-size padding and cropping

A second measurement compares NGI2 with the pre-NGI2 hybrid (`3e635ba`)
using the same 16 tiles and all seven presets. The control receives manually
mixed-padded input; NGI2 receives the original odd-sized input. Each NGI2 leaf
payload is byte-identical to its control. The index adds just 12–13 bytes per
tile, or 0.00265 percentage points of useful input size.
This compares a standalone NCF1 leaf with NGI2 plus that leaf, not NGI1 with
NGI2. The two index versions have identical byte counts for these dimensions;
the 12–13 bytes are the net container overhead, not a format-version increase.

| Preset | Manual size % | NGI2 size % | Manual encode | NGI2 encode | Manual decode + crop | NGI2 decode |
|---|---:|---:|---:|---:|---:|---:|
| faster | 23.8182 | 23.8208 | 12.61 | 12.39 | 136.15 | 139.22 |
| fast | 23.6780 | 23.6807 | 12.15 | 11.80 | 136.54 | 139.07 |
| balanced | 23.4987 | 23.5013 | 10.24 | 10.51 | 127.03 | 129.73 |
| small | 23.2790 | 23.2816 | 3.94 | 4.05 | 131.42 | 132.76 |
| medium | 23.8169 | 23.8195 | 4.35 | 4.35 | 139.03 | 142.15 |
| slow | 23.6119 | 23.6146 | 0.80 | 0.80 | 140.42 | 143.33 |
| slower | 23.3320 | 23.3346 | 0.75 | 0.75 | 126.45 | 128.25 |

Native C timing, GCC 11.4 Release, EPYC 7J13 / AVX2, pinned core: three
interleaved encodes and 31 alternating decodes after warmup per case. Manual
padding is outside the control timer; NGI2 padding is included. Both decode
timers include cropping into a reused logical-size destination. Every decode
is verified. Aggregate rates use summed case medians; per-case decode speed
ratios (NGI2/control) have mean/median/min/max
1.01872 / 1.01835 / 0.99614 / 1.04508. The host was shared; these results show
no observed decode regression, not a claimed decoder-kernel speed improvement.

The caller-buffer APIs retain their signatures and logical output sizes.
Contiguous unpadded regions decode directly into the caller's buffer. Other
regions share one padded workspace across leaves within the call, followed by
one crop/scatter into the final destination. There is no intermediate
logical-size leaf buffer. Encoding likewise reuses gathering/padding storage;
aligned channels-first full-XY slabs read directly from the input. Workspace
reuse across separate API calls is not exposed by the existing API.

## Build and checks

With the project's existing toolchain available:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DVC_DELTA3D_BUILD_TESTS=OFF -DVC_DELTA3D_MODERN_SMOKE=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The smoke configuration includes C API, frame, header, selector, legacy,
filter, rANS and C++ adapter checks. Regression coverage includes all presets,
AVX2/plain-C byte equivalence, unequal axes, 96-wide runtime geometry,
width 1024, zero fields, both channel layouts, independently decoded rectangular
leaves, oversized-field subdivision and malformed input.

Python wrapper tests, using a built package with the existing Zarr entry point:

```sh
python -m pytest -q tests/test_python.py tests/test_modern.py \
  tests/test_indexed.py tests/test_fallback.py tests/test_zarr3.py
```

ASan/UBSan runs cover the native frame and C API tests. No new dependencies or
approximate arithmetic are introduced. AVX-512 compiles but has not been
executed on the available hosts; ARM/NEON and WASM runtime validation remain
outstanding. Very large single leaves can use more fitting memory than the
old many-cubes policy; explicit indexed partitioning remains available.
