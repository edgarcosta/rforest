#include <assert.h>
#include <stdlib.h>
#include "hwmem.h"
#include "hwmpz.h"
#include "rtree.h"
#include "rforest.h"

#define _max(a,b) ((a)>(b)?(a):(b))

void rforest_ex (void **A, void *V, const void *M_poly, int deg, mpz_t *m, long kbase, long *ks, long n, mpz_t z, int kappa, const rforest_ops *ops)
{
    assert ( A && V && M_poly && deg >= 0 && m && ks && n >= 0 && kappa >= 0 );
    if ( !n ) return;

    int ell = _ui_len(n) - kappa;
    if ( ell < 0 ) ell = 0;

    hw_mem_init(0);
    hw_mpz_setup();

    if ( !ell ) {

        void *Mk = ops->m_alloc(ops->ctx);
        void *tmp = ops->s_alloc(ops->ctx);
        for ( long k = kbase, i = 0 ; i < n ; i++ ) {
            long nextk = ks[i];  assert(nextk >= k);
            while ( k < nextk ) {
                ops->m_eval (Mk, M_poly, deg, k++, ops->ctx);
                ops->s_act(tmp, V, Mk, ops->ctx);
                ops->s_reduce(V, tmp, z, ops->ctx);
            }
            ops->s_reduce_hard (A[i], V, m[i], ops->ctx);
            mpz_divexact (z, z, m[i]);
            ops->s_reduce (V, V, z, ops->ctx);
        }
        ops->m_free (Mk, ops->ctx);
        ops->s_free (tmp, ops->ctx);

    } else {

        void *W0 = ops->m_alloc(ops->ctx), *W1 = ops->m_alloc(ops->ctx);
        mpz_t **mtree = rtree_alloc (ell, 1);
        void ***Mtree = ops->m_tree_alloc(ell, ops->ctx);
        void ***Rtree = ops->s_tree_alloc(ell, ops->ctx);
        void *tmp = ops->s_alloc(ops->ctx);
        long i, s, k = kbase, t = 1L << ell;
        for ( s = 0 ; s <= n ; s += t ) {
            long i0 = s;
            long i1 = i0+t;

            if ( !i0 ) mpz_set_one(mtree[ell][0]);
            for ( long i = i0?i0:1 ; i < i1 ; i++ ) if ( i <= n ) mpz_set (mtree[ell][i-i0],m[i-1]); else mpz_set_one(mtree[ell][i-i0]);

            // set leaves of matrix tree
            long leafj = 0;
            for ( i = i0 ; i < i1 && i < n ; i++, leafj++ ) {
                void *Mk = Mtree[ell][leafj];
                long nextk = ks[i];  assert(nextk >= k);
                if ( k == nextk ) ops->m_set_one (Mk, ops->ctx); else ops->m_eval (Mk, M_poly, deg, k++, ops->ctx);
                while ( k < nextk ) {
                    ops->m_copy (W0, Mk, ops->ctx);
                    ops->m_eval (W1, M_poly, deg, k++, ops->ctx);
                    ops->m_mul (Mk, W0, W1, ops->ctx);
                }
            }
            for ( ; i < i1 ; i++, leafj++ ) ops->m_set_one (Mtree[ell][leafj], ops->ctx);

            rtree_build (mtree, ell, 1);  rtree_build_ex (Mtree, ell, ops);
            rtree_reduce_rows_ex (Rtree, V, Mtree, mtree, ell, ops);

            for ( i = i0?i0:1 ; i < i1 && i <= n ; i++ ) {
                ops->s_reduce_hard (A[i-1], Rtree[ell][i-i0], m[i-1], ops->ctx);
            }
            mpz_divexact (z, z, mtree[0][0]);
            ops->s_act(tmp, V, Mtree[0][0], ops->ctx);
            ops->s_reduce(V, tmp, z, ops->ctx);
        }
        ops->s_free (tmp, ops->ctx);
        ops->m_free (W0, ops->ctx); ops->m_free (W1, ops->ctx);
        rtree_free (mtree, ell, 1);
        ops->m_tree_free (Mtree, ell, ops->ctx);
        ops->s_tree_free (Rtree, ell, ops->ctx);
    }

    hw_mpz_clear();
    hw_mem_clear();

    ops->s_reduce_hard (V, V, z, ops->ctx);
}

void rforest (mpz_t *A, mpz_t *V, int rows, mpz_t *M, int deg, int dim, mpz_t *m, long kbase, long *ks, long n, mpz_t z, int kappa)
{
    rforest_ops ops;
    rforest_ops_general_init(&ops, dim, rows);

    int sn = rows * dim;
    void **A_ptrs = malloc(n * sizeof(void*));
    for (long i = 0; i < n; i++)
        A_ptrs[i] = (void*)(A + i * sn);

    rforest_ex (A_ptrs, (void*)V, (const void*)M, deg, m, kbase, ks, n, z, kappa, &ops);

    free(A_ptrs);
    rforest_ops_general_clear(&ops);
}


void mproduct (mpz_t z, mpz_t *m, long n)
{
    mpz_t *w = mpz_vec_alloc_and_init (n);
    mpz_vec_set (w, m, n);
    mpz_vec_product (z, w, n);
}
