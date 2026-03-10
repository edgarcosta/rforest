#include <assert.h>
#include "hwmem.h"
#include "hwmpz.h"
#include "rtree.h"
#include "rforest.h"

#define _max(a,b) ((a)>(b)?(a):(b))

void rforest_ex (mpz_t *A, mpz_t *V, int rows, mpz_t *M, int deg, int dim, mpz_t *m, long kbase, long *ks, long n, mpz_t z, int kappa, const rforest_ops *ops)
{
    int mn = ops->msize(dim, ops->ctx);  // entries per ring element (dim*dim for general)
    int vn = rows * dim;                 // entries in V (row-vectors always have dim entries per row)

    assert ( A && V && rows > 0 && M && deg >= 0 && dim > 0 && m && ks && n >= 0 && kappa >= 0 );
    if ( !n ) return;

    int ell = _ui_len(n) - kappa;
    if ( ell < 0 ) ell = 0;

    hw_mem_init(0);
    hw_mpz_setup();

    // working space
    mpz_t *w = mpz_vec_alloc_and_init2 (_max(deg,vn)+1, mpz_bits(z));

    if ( !ell ) {

        mpz_t *Mk = mpz_vec_alloc_and_init (mn);
        mpz_t *tmp = mpz_vec_alloc_and_init (vn);
        for ( long k = kbase, i = 0 ; i < n ; i++ ) {
            long nextk = ks[i];  assert(nextk >= k);
            while ( k < nextk ) {
                ops->eval_si (Mk, M, dim, deg, k++, w, ops->ctx);
                ops->rmult(tmp, V, rows, Mk, dim, w[0], ops->ctx);
                ops->mod(V, tmp, vn, z, ops->ctx);
            }
            ops->mod_hard (A+i*vn, V, vn, m[i], ops->ctx);
            mpz_divexact (z, z, m[i]);
            ops->mod (V, V, vn, z, ops->ctx);
        }
        mpz_vec_clear_and_free (tmp, vn);
        mpz_vec_clear_and_free (Mk, mn);

    } else {

        mpz_t *W0 = mpz_vec_alloc_and_init (mn), *W1 = mpz_vec_alloc_and_init (mn);
        mpz_t **mtree = rtree_alloc (ell, 1), **Mtree = rtree_alloc (ell, mn), **Rtree = rtree_alloc (ell, vn);
        mpz_t *tmp = mpz_vec_alloc_and_init (vn);
        long i, s, k = kbase, t = 1L << ell;
        for ( s = 0 ; s <= n ; s += t ) {
            long i0 = s;
            long i1 = i0+t;

            if ( !i0 ) mpz_set_one(mtree[ell][0]);
            for ( long i = i0?i0:1 ; i < i1 ; i++ ) if ( i <= n ) mpz_set (mtree[ell][i-i0],m[i-1]); else mpz_set_one(mtree[ell][i-i0]);

            // set leaves of matrix tree
            mpz_t *Mk = Mtree[ell];
            for ( i = i0 ; i < i1 && i < n ; i++, Mk += mn ) {
                long nextk = ks[i];  assert(nextk >= k);
                if ( k == nextk ) ops->set_one (Mk, dim, ops->ctx); else ops->eval_si (Mk, M, dim, deg, k++, w, ops->ctx);
                while ( k < nextk ) {
                    mpz_vec_set (W0, Mk, mn);
                    ops->eval_si (W1, M, dim, deg, k++, w, ops->ctx);
                    ops->mult (Mk, W0, W1, dim, w[0], ops->ctx);
                }
            }
            for ( ; i < i1 ; i++, Mk += mn ) ops->set_one (Mk, dim, ops->ctx);

            rtree_build (mtree, ell, 1);  rtree_build_ex (Mtree, ell, dim, ops);
            rtree_reduce_rows_ex (Rtree, V, Mtree, mtree, ell, dim, rows, ops);

            for ( i = i0?i0:1 ; i < i1 && i <= n ; i++ ) {
                ops->mod_hard (A+(i-1)*vn, Rtree[ell] + (i-i0)*vn, vn, m[i-1], ops->ctx);
            }
            mpz_divexact (z, z, mtree[0][0]);
            ops->rmult(tmp, V, rows, Mtree[0], dim, w[0], ops->ctx);
            ops->mod(V, tmp, vn, z, ops->ctx);
        }
        mpz_vec_clear_and_free (tmp, vn);
        mpz_vec_clear_and_free (W0, mn); mpz_vec_clear_and_free (W1, mn);
        rtree_free (mtree, ell, 1);  rtree_free (Mtree, ell, mn);  rtree_free (Rtree, ell, vn);
    }

    mpz_vec_clear_and_free (w, _max(deg,vn)+1);
    hw_mpz_clear();
    hw_mem_clear();

    mpz_vec_mod_naive (V, V, vn, z);
}

void rforest (mpz_t *A, mpz_t *V, int rows, mpz_t *M, int deg, int dim, mpz_t *m, long kbase, long *ks, long n, mpz_t z, int kappa)
{
    rforest_ex (A, V, rows, M, deg, dim, m, kbase, ks, n, z, kappa, &rforest_ops_general);
}


void mproduct (mpz_t z, mpz_t *m, long n)
{
    mpz_t *w = mpz_vec_alloc_and_init (n);
    mpz_vec_set (w, m, n);
    mpz_vec_product (z, w, n);
}
