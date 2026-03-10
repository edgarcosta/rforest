#ifndef _RFOREST_OPS_INCLUDE_
#define _RFOREST_OPS_INCLUDE_

#include <gmp.h>

/*
    Pluggable ring arithmetic for rforest.

    The rforest algorithm evaluates a transition matrix M(x) at many points
    using remainder forests.  By default M is a dim x dim matrix over Z[x],
    so each "ring element" is a dim x dim integer matrix (dim^2 mpz_t's).

    When M has special algebraic structure (e.g. it lives in a truncated
    polynomial ring), elements can be stored more compactly.  The rforest_ops
    struct abstracts the arithmetic so rforest_ex() works with any ring.

    Storage convention
    ------------------
    - "dim" is the row-vector length: V has rows*dim entries, A has n*rows*dim.
    - msize(dim) is the ring element size: dim*dim for general matrices,
      or fewer for structured rings (e.g. dim for univariate truncated polys).
    - The Mtree stores elements of msize(dim) entries per node.
    - The Rtree stores rows*dim entries per node (row-vectors, not ring elements).
    - rmult(C, A, r, B, dim, w, ctx): A and C have r*dim entries (r row-vectors),
      B has msize(dim) entries (one ring element).
    - eval_si(Y, M, dim, deg, x, w, ctx): M has msize(dim)*(deg+1) entries
      (a polynomial in x with ring-element coefficients), Y has msize(dim) entries.
*/

typedef struct rforest_ops_s {
    void *ctx;

    /* Number of mpz_t entries per ring element.
       For general matrices: d*d.
       For Z[x1,...,xn]/(x1,...,xn)^e: C(n+e-1, n). */
    int (*msize)(int d, void *ctx);

    /* Set element to multiplicative identity. */
    void (*set_one)(mpz_t *M, int d, void *ctx);

    /* Ring multiplication: C = A * B.  w is a workspace mpz_t.
       A, B, C each have msize(d) entries.  C must not alias A or B. */
    void (*mult)(mpz_t *C, mpz_t *A, mpz_t *B, int d, mpz_t w, void *ctx);

    /* Row-vector multiplication: C = A * B.
       A, C have r*d entries (r row-vectors of length d).
       B has msize(d) entries (one ring element).
       C must not alias A or B. */
    void (*rmult)(mpz_t *C, mpz_t *A, int r, mpz_t *B, int d, mpz_t w, void *ctx);

    /* Evaluate a polynomial ring element at an integer x.
       M has msize(d)*(deg+1) entries: coefficients of x^0, x^1, ..., x^deg,
       each being a ring element of msize(d) mpz_t's.
       Y has msize(d) entries: the evaluated ring element.
       w points to deg+1 workspace mpz_t's. */
    void (*eval_si)(mpz_t *Y, mpz_t *M, int d, int deg, long x, mpz_t *w, void *ctx);

    /* Soft modular reduction: A[i] = B[i] mod m for i in [0,n).
       Skips reduction if entries are already small enough. */
    void (*mod)(mpz_t *A, mpz_t *B, long n, mpz_t m, void *ctx);

    /* Hard modular reduction: always reduces, no size check. */
    void (*mod_hard)(mpz_t *A, mpz_t *B, long n, mpz_t m, void *ctx);
} rforest_ops;

/* General matrix ops: msize(d) = d*d.  Wraps the existing mpz_matrix_* and
   mpz_rmatrix_* functions.  This is the default used by rforest(). */
extern const rforest_ops rforest_ops_general;

/* Extended entry point with pluggable ring ops.  Same semantics as rforest()
   except ring element arithmetic is dispatched through ops. */
void rforest_ex(mpz_t *A, mpz_t *V, int rows, mpz_t *M, int deg, int dim,
                mpz_t *m, long kbase, long *ks, long n, mpz_t z, int kappa,
                const rforest_ops *ops);

#endif
