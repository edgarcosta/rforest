# Pluggable monoid/set abstraction for `rforest`

## Summary

- Add `rforest_ops` abstraction: opaque `void*` elements with 18 callbacks covering lifecycle, algebra, and tree management for monoid M (transition elements) and set S (row-vectors)
- `rforest_ex()` works with any ring representation — framework never inspects element internals
- Stack-allocated ops with init/clear lifecycle
- `tpoly_ring`: truncated polynomial ring Z[x₁,...,xₙ]/(x₁,...,xₙ)^e with precomputed convolution table
- Naive and FFT-accelerated ring multiply via `zz_mpnfft_poly_tconv()` in `mpnfft.c`
- Built-in helpers (`rforest_mpz_tree_alloc/free`) for the common case of `mpz_t`-backed ops
- Benchmarked up to N=5,000,000: no measurable regression on the general-case elliptic curve workload

## Motivation

The rforest library evaluates transition matrices M(x) at many points using remainder forests. Currently it stores d×d general matrices (d² entries). Many applications have transition matrices with special algebraic structure — they live in truncated polynomial rings Z[x₁,...,xₙ]/(x₁,...,xₙ)^e, where elements have only C(n+e-1,n) coefficients. For example:

| Ring | Entries per element | General matrix |
|------|-------------------|----------------|
| n=0 (scalar) | 1 | d² |
| n=1, e=d (univariate / UTT) | d | d² |
| n=2, e=3 (bivariate) | 6 | 36 |

This PR adds native support via an `rforest_ops` abstraction that cleanly separates the algebraic structures.

## New files

| File | Purpose |
|------|---------|
| `rforest_ops.h` | `rforest_ops` struct (18 opaque callbacks), `rforest_ex()` declaration, tree helpers |
| `rforest_ops.c` | General matrix ops with `general_ctx` storing `dim`, `rows`, and workspace |
| `tpoly_ring.h` | `tpoly_ring` context struct, ring operation declarations |
| `tpoly_ring.c` | Ring init (monomial enumeration, convolution table), naive/FFT multiply, `rforest_ops_tpoly_init/clear` |
| `bench_rforest.c` | Benchmark program sweeping N ∈ {10⁴, 10⁵, 10⁶} and κ ∈ {3, 4} |
| `test_tpoly.c` | 94 correctness tests |

## Modified files

| File | Changes |
|------|---------|
| `rforest.h` | Includes `rforest_ops.h` |
| `rforest.c` | `rforest_ex()` takes `void **A, void *V, const void *M_poly` and uses opaque ops; `rforest()` builds `void**` wrapper |
| `rtree.h` | `rtree_build_ex` and `rtree_reduce_rows_ex` take `void***` trees |
| `rtree.c` | `_ex` functions use opaque ops callbacks and `tree[i][j]` indexing |
| `mpnfft.h` | Declares `zz_mpnfft_poly_tconv` |
| `mpnfft.c` | Implements `zz_mpnfft_poly_tconv` — FFT-domain truncated convolution |
| `mpzfft.h` | Adds `mpzfft_tconv` inline wrapper |
| `hwmpz.c` | Adds `_tpoly_get_moduli()` accessor for the static FFT moduli |
| `makefile` | New `.o` files, headers, dependencies, and targets |

## Design

### `rforest_ops` struct

```c
typedef struct rforest_ops_s {
    void *ctx;

    /* M-element lifecycle */
    void *(*m_alloc)(void *ctx);
    void  (*m_free)(void *M, void *ctx);
    void  (*m_copy)(void *dst, const void *src, void *ctx);

    /* Monoid M operations */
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

    /* Set S operations (M-action and N-action) */
    void (*s_act)(void *C, const void *S, const void *M, void *ctx);
    void (*s_reduce)(void *A, const void *B, mpz_t m, void *ctx);
    void (*s_reduce_hard)(void *A, const void *B, mpz_t m, void *ctx);

    /* S tree lifecycle */
    void ***(*s_tree_alloc)(int ell, void *ctx);
    void    (*s_tree_free)(void ***tree, int ell, void *ctx);
} rforest_ops;
```

Elements are opaque `void*` pointers. The ops own all lifecycle: allocation, deallocation, copying, and tree construction. The framework never inspects element internals. Workspace (`mpz_t w`) is stored in the ops context, not passed by the framework.

**Lifecycle:** Stack-allocated with init/clear:
```c
rforest_ops ops;
rforest_ops_general_init(&ops, dim, rows);   // or rforest_ops_tpoly_init(&ops, nvars, trunc, rows)
rforest_ex(A_ptrs, V, M, deg, m, kbase, ks, n, z, kappa, &ops);
rforest_ops_general_clear(&ops);             // or rforest_ops_tpoly_clear(&ops)
```

### `rforest_ex` signature

```c
void rforest_ex(void **A, void *V, const void *M_poly, int deg,
                mpz_t *m, long kbase, long *ks, long n, mpz_t z, int kappa,
                const rforest_ops *ops);
```

`rforest()` is a backward-compatible wrapper that constructs general ops on the stack and builds the `void**` array from the flat `mpz_t*`.

### Built-in tree helpers

For ops backed by flat `mpz_t` arrays (the common case):
```c
void ***rforest_mpz_tree_alloc(int ell, int n);  // contiguous backing + pointer index
void    rforest_mpz_tree_free(void ***tree, int ell, int n);
```

Both built-in ops implementations (general matrix and tpoly ring) use these.

### Convolution table

The `tpoly_ring` precomputes, for each output monomial γ, the list of (α, β) pairs with α + β = γ. This table is built once at init and shared by:

- **Naive path:** direct loop over pairs, O(total\_pairs) multiplications
- **FFT path:** `zz_mpnfft_poly_tconv()` does the same loop in FFT domain, reusing existing `chunk_mul`/`chunk_addmul`/`chunk_reduce` helpers from `mpnfft.c`

### FFT dispatch

`tpoly_mult()` and `tpoly_rmult()` automatically choose naive vs FFT based on total entry size, using the same crossover heuristics as the existing matrix multiply code.

## Benchmarks

No measurable regression on the general-case elliptic curve workload (y² = x³ + x + 1), tested against main up to N=5,000,000:

| N | κ | main | opaque ops | Diff |
|---|---|------|------------|------|
| 100,000 | 3 | 0.163s | 0.163s | 0% |
| 100,000 | 4 | 0.140s | 0.141s | +0.7% |
| 1,000,000 | 3 | 3.052s | 3.035s | -0.6% |
| 1,000,000 | 4 | 2.652s | 2.654s | +0.1% |
| 2,000,000 | 3 | 7.335s | 7.379s | +0.6% |
| 2,000,000 | 4 | 6.506s | 6.503s | 0% |
| 5,000,000 | 3 | 22.036s | 22.044s | 0% |
| 5,000,000 | 4 | 19.820s | 19.992s | +0.9% |

All differences are within run-to-run noise. Trace sums match exactly.

## Test plan

- [x] `make clean && make` compiles without warnings
- [x] `./test_rforest 1 1 1000 3` produces trace sum −80 (unchanged)
- [x] `./test_tpoly` → 94 passed, 0 failed
- [x] `./bench_rforest` → timings match pre-refactor baseline

### What `test_tpoly` covers

1. **Scalar ring** (n=0): multiply, identity
2. **Univariate ring** (n=1, e=4): multiply, compare against inflated UTT matrix, commutativity, associativity, identity
3. **Bivariate ring** (n=2, e=3): monomial counts, identity, commutativity, associativity, compare against inflated 6×6 matrix
4. **rmult**: row-vector × ring element with manual verification
5. **eval\_si**: polynomial evaluation correctness
6. **ops construction**: `rforest_ops_tpoly_init/clear` lifecycle, opaque `void*` callbacks
7. **FFT vs naive**: univariate and bivariate with 2000-bit random entries
8. **End-to-end**: `rforest_ex` with tpoly ops matches `rforest` with general ops on the same UTT transition matrix
