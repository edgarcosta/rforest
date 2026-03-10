#ifndef _RFOREST_OPS_INCLUDE_
#define _RFOREST_OPS_INCLUDE_

#include <gmp.h>

/*
    Pluggable ring arithmetic for rforest.

    The rforest algorithm evaluates a transition matrix M(x) at many points
    using remainder forests.  This abstraction factors the computation into
    three algebraic structures:

      N  -- moduli monoid (product tree of integers, handled by rtree_build)
      M  -- transition element monoid (Mtree: elements multiply, have identity)
      S  -- set with M-action and N-action (Rtree: row-vectors acted on by
           M-elements and reduced modulo N-elements)

    The rforest_ops struct provides the arithmetic for M and S.  The monoid N
    is always Z (integer moduli), handled by existing rtree code.

    Representation
    --------------
    Elements are opaque void* pointers.  The ops own all lifecycle management:
    allocation, deallocation, copying, and tree construction.  The framework
    (rforest_ex, rtree_build_ex, rtree_reduce_rows_ex) never inspects element
    internals -- it treats them as black boxes passed to the callbacks.

    Trees are void*** where tree[i] is level i (a void** array of 2^i element
    pointers) and tree[i][j] is element j at level i.  For ops backed by flat
    mpz_t arrays, the helpers rforest_mpz_tree_alloc/free provide standard
    tree construction with contiguous backing storage and a pointer index.

    See DESIGN.md for a comparison against alternative abstraction levels.
*/

typedef struct rforest_ops_s {
    void *ctx;

    /* --- M-element lifecycle --- */

    /* Allocate and initialize one M-element. */
    void *(*m_alloc)(void *ctx);

    /* Clear and free one M-element. */
    void (*m_free)(void *M, void *ctx);

    /* Copy: dst = src.  Must handle dst == src (no-op). */
    void (*m_copy)(void *dst, const void *src, void *ctx);

    /* --- Monoid M (transition elements in Mtree) --- */

    /* Set element to multiplicative identity. */
    void (*m_set_one)(void *M, void *ctx);

    /* Monoid multiplication: C = A * B.
       C must not alias A or B. */
    void (*m_mul)(void *C, const void *A, const void *B, void *ctx);

    /* Evaluate a polynomial M-element at an integer x.
       M_poly contains deg+1 M-element coefficients (packed by the caller).
       Y is a single M-element (output). */
    void (*m_eval)(void *Y, const void *M_poly, int deg, long x, void *ctx);

    /* Soft modular reduction of one M-element. */
    void (*m_reduce)(void *A, const void *B, mpz_t m, void *ctx);

    /* --- M-element tree lifecycle --- */

    /* Allocate an Mtree with levels 0..ell.
       Returns void*** where tree[i][j] is element j at level i,
       with 2^i elements per level. */
    void ***(*m_tree_alloc)(int ell, void *ctx);

    /* Free an Mtree allocated by m_tree_alloc. */
    void (*m_tree_free)(void ***tree, int ell, void *ctx);

    /* --- S-element lifecycle --- */

    void *(*s_alloc)(void *ctx);
    void (*s_free)(void *S, void *ctx);
    void (*s_copy)(void *dst, const void *src, void *ctx);

    /* --- Set S (row-vectors in Rtree) with M-action and N-action --- */

    /* Action of M on S: C = S * M.
       C must not alias S or M. */
    void (*s_act)(void *C, const void *S, const void *M, void *ctx);

    /* Soft modular reduction of one S-element. */
    void (*s_reduce)(void *A, const void *B, mpz_t m, void *ctx);

    /* Hard modular reduction of one S-element. */
    void (*s_reduce_hard)(void *A, const void *B, mpz_t m, void *ctx);

    /* --- S-element tree lifecycle --- */

    void ***(*s_tree_alloc)(int ell, void *ctx);
    void (*s_tree_free)(void ***tree, int ell, void *ctx);
} rforest_ops;

/* General matrix ops: wraps the existing mpz_matrix_* and mpz_rmatrix_*
   functions.  Internally, M-elements are dim*dim mpz_t arrays,
   S-elements are rows*dim mpz_t arrays. */
void rforest_ops_general_init(rforest_ops *ops, int dim, int rows);
void rforest_ops_general_clear(rforest_ops *ops);

/* Helpers for ops implementations backed by flat mpz_t arrays.
   Allocate/free a tree with contiguous mpz_t backing storage per level
   and a pointer index overlay.  n = number of mpz_t's per element. */
void ***rforest_mpz_tree_alloc(int ell, int n);
void rforest_mpz_tree_free(void ***tree, int ell, int n);

/* Extended entry point with pluggable ring ops.
   A is void** with n entries (pre-allocated S-elements, filled on return).
   V is a single S-element (updated on return).
   M_poly contains deg+1 M-element coefficients (packed by the caller). */
void rforest_ex(void **A, void *V, const void *M_poly, int deg,
                mpz_t *m, long kbase, long *ks, long n, mpz_t z, int kappa,
                const rforest_ops *ops);

#endif
