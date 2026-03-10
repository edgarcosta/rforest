# Design notes: `rforest_ops` abstraction level

## Context

The `rforest_ops` struct abstracts the algebra used inside the remainder forest.
The algorithm operates on three structures:

- **N** — moduli monoid (always Z, handled by `rtree_build`)
- **M** — transition element monoid (Mtree: multiply, identity, polynomial eval)
- **S** — set with M-action and N-action (Rtree: row-vectors)

## Design: opaque `void*` elements

Elements are opaque `void*` pointers.  The ops own all lifecycle management:
allocation, deallocation, copying, and tree construction.  The framework
(`rforest_ex`, `rtree_build_ex`, `rtree_reduce_rows_ex`) never inspects
element internals.

```c
typedef struct rforest_ops_s {
    void *ctx;

    /* M-element lifecycle */
    void *(*m_alloc)(void *ctx);
    void  (*m_free)(void *M, void *ctx);
    void  (*m_copy)(void *dst, const void *src, void *ctx);

    /* M operations */
    void (*m_set_one)(void *M, void *ctx);
    void (*m_mul)(void *C, const void *A, const void *B, void *ctx);
    void (*m_eval)(void *Y, const void *M_poly, int deg, long x, void *ctx);
    void (*m_reduce)(void *A, const void *B, mpz_t m, void *ctx);

    /* M tree lifecycle */
    void ***(*m_tree_alloc)(int ell, void *ctx);
    void    (*m_tree_free)(void ***tree, int ell, void *ctx);

    /* S-element lifecycle */
    void *(*s_alloc)(void *ctx);
    void  (*s_free)(void *S, void *ctx);
    void  (*s_copy)(void *dst, const void *src, void *ctx);

    /* S operations */
    void (*s_act)(void *C, const void *S, const void *M, void *ctx);
    void (*s_reduce)(void *A, const void *B, mpz_t m, void *ctx);
    void (*s_reduce_hard)(void *A, const void *B, mpz_t m, void *ctx);

    /* S tree lifecycle */
    void ***(*s_tree_alloc)(int ell, void *ctx);
    void    (*s_tree_free)(void ***tree, int ell, void *ctx);
} rforest_ops;
```

Trees are `void***` where `tree[i][j]` is element `j` at level `i`.

**Caller code:**
```c
rforest_ops ops;
rforest_ops_tpoly_init(&ops, nvars, trunc, rows);

// The caller knows the concrete type — allocates directly
mpz_t *V = mpz_vec_alloc_and_init(rows * nm);
mpz_t *M = mpz_vec_alloc_and_init(nm * (deg + 1));
mpz_t *A_flat = mpz_vec_alloc_and_init(n * rows * nm);
void **A = malloc(n * sizeof(void*));
for (long i = 0; i < n; i++) A[i] = A_flat + i * rows * nm;

rforest_ex(A, V, M, deg, m, kbase, ks, n, z, kappa, &ops);
```

## Built-in helpers for `mpz_t`-based ops

For ops backed by flat `mpz_t` arrays (the common case), the library provides:

```c
void ***rforest_mpz_tree_alloc(int ell, int n);
void    rforest_mpz_tree_free(void ***tree, int ell, int n);
```

These allocate contiguous `mpz_t` backing storage per level with a pointer
index overlay, giving the same memory layout as the old `rtree_alloc` behind
the opaque tree interface.  Both built-in ops implementations (general matrix
and tpoly ring) use these helpers.

## Design tradeoffs

### What this design provides

- **Complete representation freedom.**  Elements can be `mpz_t` arrays, machine
  words, FLINT types, or any other representation.  The framework is purely a
  scheduling algorithm over abstract algebra.

- **Clean abstraction boundary.**  The framework never indexes into elements,
  never allocates them, never computes their sizes.  All knowledge of element
  internals is confined to the ops implementation.

- **Workspace is ops-internal.**  The old design passed a framework-allocated
  `mpz_t w` workspace to `m_mul` and `s_act`.  Now each ops stores workspace in
  its context, eliminating the framework's responsibility for sizing it.

### What it costs

- **More callbacks.**  20 function pointers vs the 7 in the flat-array design.
  Most of the new ones (alloc, free, copy, tree_alloc, tree_free) are one-liners
  for `mpz_t`-based implementations.

- **Pointer index for trees.**  Each tree level has a `void**` array of element
  pointers in addition to the contiguous backing storage.  Overhead is
  `2^(ell+1) * sizeof(void*)` total, small relative to the actual `mpz_t` data.

- **`void**` for output array.**  `rforest_ex` takes `void **A` instead of a
  flat `mpz_t*`.  The backward-compatible `rforest()` wrapper builds this array.
  Cost is `n * sizeof(void*)`, negligible.

### Performance

Benchmarked on the general-matrix elliptic curve workload (y^2 = x^3 + x + 1).
No measurable regression vs the flat-array design:

| N | kappa | flat mpz_t | opaque void* | Diff |
|---|---|---|---|---|
| 10,000 | 3 | 0.011s | 0.011s | 0% |
| 10,000 | 4 | 0.008s | 0.008s | 0% |
| 100,000 | 3 | 0.174s | 0.161s | -7% |
| 100,000 | 4 | 0.140s | 0.140s | 0% |
| 1,000,000 | 3 | 3.023s | 3.035s | +0.4% |
| 1,000,000 | 4 | 2.638s | 2.645s | +0.3% |

All differences are within run-to-run noise.  Trace sums match exactly.

## Alternative considered: flat `mpz_t` arrays with `m_len`/`s_len`

An earlier iteration used flat `mpz_t` arrays with `m_len` and `s_len` fields
in the ops struct.  The framework handled allocation, copying, and tree layout
using these sizes.  This had 7 callbacks and no pointer overhead, but coupled
the framework to the `mpz_t` representation:

- Elements had to be contiguous `mpz_t` arrays.
- Tree code (`rtree_alloc`, `mpz_vec_set`) knew element internals.
- Workspace was allocated and sized by the framework.

This was a simplicity-over-generality choice appropriate when all elements
naturally map to `mpz_t` arrays.  The opaque design was adopted because:

1. It cleanly separates scheduling from representation.
2. It opens the door to non-`mpz_t` element types without framework changes.
3. The performance cost is unmeasurable.
4. The additional boilerplate is confined to ops implementations.
