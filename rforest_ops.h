#ifndef _RFOREST_OPS_INCLUDE_
#define _RFOREST_OPS_INCLUDE_

#include <gmp.h>

/*
    Pluggable ring arithmetic for rforest.

    The rforest algorithm evaluates a transition matrix M(x) at many points
    using remainder forests.  This abstraction factors the computation into
    three algebraic structures:

      N  — moduli monoid (product tree of integers, handled by rtree_build)
      M  — transition element monoid (Mtree: elements multiply, have identity)
      S  — set with M-action and N-action (Rtree: row-vectors acted on by
           M-elements and reduced modulo N-elements)

    The rforest_ops struct provides the arithmetic for M and S.  The monoid N
    is always Z (integer moduli), handled by existing rtree code.

    Element sizes
    -------------
    - m_len: number of mpz_t's per M-element.
      For general d×d matrices: d*d.
      For Z[x₁,...,xₙ]/(x₁,...,xₙ)^e: C(n+e-1, n).

    - s_len: number of mpz_t's per S-element.
      For general matrices with r rows: r*d.
      For ring ops with r rows: r*C(n+e-1, n).

    Both are set by the constructor and read by rforest_ex for tree allocation.
    No dim or rows parameters appear in the callbacks — they are absorbed
    into ctx.
*/

typedef struct rforest_ops_s {
    void *ctx;
    int m_len;    /* mpz_t's per monoid element */
    int s_len;    /* mpz_t's per set element */

    /* --- Monoid M (transition elements in Mtree) --- */

    /* Set element to multiplicative identity. */
    void (*m_set_one)(mpz_t *M, void *ctx);

    /* Monoid multiplication: C = A * B.  w is a workspace mpz_t.
       A, B, C each have m_len entries.  C must not alias A or B. */
    void (*m_mul)(mpz_t *C, mpz_t *A, mpz_t *B, mpz_t w, void *ctx);

    /* Evaluate a polynomial M-element at an integer x.
       M has m_len*(deg+1) entries: coefficients of x^0, ..., x^deg.
       Y has m_len entries.  w points to deg+1 workspace mpz_t's. */
    void (*m_eval)(mpz_t *Y, mpz_t *M, int deg, long x, mpz_t *w, void *ctx);

    /* Soft modular reduction of one M-element (m_len entries). */
    void (*m_reduce)(mpz_t *A, mpz_t *B, mpz_t m, void *ctx);

    /* --- Set S (row-vectors in Rtree) with M-action and N-action --- */

    /* Action of M on S: C = S * M.
       S and C have s_len entries, M has m_len entries.
       C must not alias S or M.  w is a workspace mpz_t. */
    void (*s_act)(mpz_t *C, mpz_t *S, mpz_t *M, mpz_t w, void *ctx);

    /* Soft modular reduction of one S-element (s_len entries). */
    void (*s_reduce)(mpz_t *A, mpz_t *B, mpz_t m, void *ctx);

    /* Hard modular reduction of one S-element (s_len entries). */
    void (*s_reduce_hard)(mpz_t *A, mpz_t *B, mpz_t m, void *ctx);
} rforest_ops;

/* General matrix ops: m_len = dim*dim, s_len = rows*dim.
   Wraps the existing mpz_matrix_* and mpz_rmatrix_* functions. */
void rforest_ops_general_init(rforest_ops *ops, int dim, int rows);
void rforest_ops_general_clear(rforest_ops *ops);

/* Extended entry point with pluggable ring ops.
   A has n * ops->s_len entries (outputs).
   V has ops->s_len entries (updated on return).
   M has ops->m_len * (deg+1) entries (polynomial transition element). */
void rforest_ex(mpz_t *A, mpz_t *V, mpz_t *M, int deg,
                mpz_t *m, long kbase, long *ks, long n, mpz_t z, int kappa,
                const rforest_ops *ops);

#endif
