# Kernel Bases: Route by Structure, Not by Name

A new operator may have no page. Before writing it from scratch, map it to one
of four structural bases. A base fixes the hardware problem: which resource is
reused, which axis is reduced, and what mapping must be proven. Names are
aliases; the base is the retrieval key.

| Base | Invariant | Dominant hardware question | Archetype card |
|---|---|---|---|
| Contraction | `out[idx] = sum_k A[idx,k] * B[k,out]` | operand reuse, MMA shape, shared-memory tile, pipeline | GEMM, attention, stencil |
| Reduction / Scan | `out[idx] = f(reduce(x, axis))` | cross-lane tree, wave size 64, accumulator width, order | row reduction, scan |
| Streaming | `out[i] = f(in[i])` | one read/one write, vector width, coalescing, aliasing | elementwise |
| Layout / Indexing | `out[perm(i)] = x[i]` | address arithmetic, coalescing, page/offset indirection | gather/scatter, transpose |

The machine-readable map is `data/kernel-bases.yaml`. `query.py` uses it only
as a fallback hint; it never overrides a direct kernel or API match.

## Routing order

1. **Direct.** Query the operator name or API symbol. Prefer a kernel/API page
   and read its contract before any code.
2. **Isomorphic.** No direct page, but the structure matches a base. Read that
   base's kernel page and copy only the topology; verify dtype, layout,
   accumulation order, boundary and tolerance against your own contract.
3. **Decompose.** A fused operator can be split into primitives from two bases
   (for example cross-product = elementwise multiply/subtract + a 3-component
   reduction). Compose the worked trees; do not claim the fused kernel exists.
4. **Source-only exit.** No page and no defensible mapping. Report the gap and
   the query that returned nothing; do not invent an implementation.

## What transfers

Transfers: thread/wave mapping, shared-memory tiling, vector width, reduction
tree, pipelining, launch geometry.

Does not transfer: dtype contracts, scale/zero-point format, masks/offsets,
accumulation order, epilogue math, tolerance, SDK/API availability.

## Worked misses

- `top-k`, `min-p`: Reduction/Scan → `kernel-sampling`. Read the sampling
  contract; do not invent a generic argmax kernel.
- `layer-norm`: Reduction/Scan → `kernel-layernorm`. Unlike RMSNorm, the mean
  is subtracted and the variance is centered.
- `block-sparse`: Layout/Indexing → `kernel-paged-attention`. The sparse
  vertical-stride index path is an addressing contract, not a new MMA.
- `vector-add`, `dropout`: Streaming → `kernel-elementwise`. The questions are
  vector width, broadcast, aliasing and mask/scale, not MMA.
- `cross-product`: decompose into Streaming + Reduction/Scan. There is no
  fused page in this snapshot.

## What not to conclude

A shared base does not mean the kernel is a drop-in replacement. The contract
section of the isomorphic page is the stop condition: if dtype, layout, mask,
accumulation order or tolerance differ, the mapping is a starting point, not a
verified implementation.
