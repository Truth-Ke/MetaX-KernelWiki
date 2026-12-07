# Standalone masked row softmax and inclusive cumprod

Build a single CUDA-C++ translation unit with `bash build.sh /tmp/row-ops.so`.
Set `MACA_PATH` and `CUCC` if your SDK is installed outside the defaults.
The exported C entry points accept contiguous device buffers and a CUDA
stream. Callers own buffer allocation and synchronization. Baseline selector
0 runs the candidate; 1 runs the row-serial control. The return value is the
CUDA launch status. Synchronize the stream to check asynchronous errors.

Masked softmax consumes FP32 logits and a uint8 keep mask. Every row must
have at least one kept lane. The block computes the maximum over kept lanes,
sums shifted exponentials, and stores zero for masked lanes. Cumprod uses
FP32 and an identity of 1 for the tail. Each block scans one row, carrying
the previous tile's product into the next tile. For rows of at most 128
elements both operators use the serial path to avoid block-wide overhead.

Round-10 uses near-one finite cumprod inputs and tests non-power-of-two
heights, one row, and a wide row in addition to the main shape.

From the Wiki root, run the [round-10 replay entry point](../../../scripts/replay-round10.py)
with the library path and a results path. It uses PyTorch for reference tensors,
stream integration and timing. The measured implementation lives in the
cucc-built library.

```bash
export CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0
python3 scripts/replay-round10.py softmax /tmp/example.so /tmp/softmax.json
python3 scripts/replay-round10.py cumprod /tmp/example.so /tmp/cumprod.json
```
