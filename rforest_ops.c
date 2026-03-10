#include <stdlib.h>
#include "hwmpz.h"
#include "rforest_ops.h"

/* --- Shared helpers for mpz_t-backed tree allocation --- */

void ***rforest_mpz_tree_alloc(int ell, int n)
{
    void ***tree = hw_malloc((ell + 1) * sizeof(void**));
    for (int i = 0; i <= ell; i++) {
        long count = 1L << i;
        mpz_t *backing = mpz_vec_alloc_and_init(n * count);
        tree[i] = hw_malloc(count * sizeof(void*));
        for (long j = 0; j < count; j++)
            tree[i][j] = (void*)(backing + j * n);
    }
    return tree;
}

void rforest_mpz_tree_free(void ***tree, int ell, int n)
{
    for (int i = 0; i <= ell; i++) {
        long count = 1L << i;
        mpz_vec_clear_and_free((mpz_t*)tree[i][0], n * count);
        hw_free(tree[i], count * sizeof(void*));
    }
    hw_free(tree, (ell + 1) * sizeof(void**));
}

/* --- General matrix ops --- */

typedef struct {
    int dim;
    int rows;
    int mn;          /* dim * dim */
    int sn;          /* rows * dim */
    mpz_t w;         /* workspace for m_mul, s_act */
    mpz_t *eval_w;   /* workspace for m_eval (allocated on first use) */
    int eval_w_cap;  /* capacity of eval_w array */
} general_ctx;

static void *general_m_alloc(void *vctx)
{
    general_ctx *c = vctx;
    return mpz_vec_alloc_and_init(c->mn);
}

static void general_m_free(void *M, void *vctx)
{
    general_ctx *c = vctx;
    mpz_vec_clear_and_free(M, c->mn);
}

static void general_m_copy(void *dst, const void *src, void *vctx)
{
    general_ctx *c = vctx;
    mpz_vec_set(dst, (mpz_t*)src, c->mn);
}

static void general_m_set_one(void *M, void *vctx)
{
    general_ctx *c = vctx;
    mpz_matrix_set_one(M, c->dim);
}

static void general_m_mul(void *C, const void *A, const void *B, void *vctx)
{
    general_ctx *c = vctx;
    mpz_matrix_mult(C, (mpz_t*)A, (mpz_t*)B, c->dim, c->w);
}

static void general_m_eval(void *Y, const void *M_poly, int deg, long x, void *vctx)
{
    general_ctx *c = vctx;
    if (deg + 1 > c->eval_w_cap) {
        if (c->eval_w) mpz_vec_clear_and_free(c->eval_w, c->eval_w_cap);
        c->eval_w = mpz_vec_alloc_and_init(deg + 1);
        c->eval_w_cap = deg + 1;
    }
    mpz_poly_matrix_eval_si(Y, (mpz_t*)M_poly, c->dim, deg, x, c->eval_w);
}

static void general_m_reduce(void *A, const void *B, mpz_t m, void *vctx)
{
    general_ctx *c = vctx;
    mpz_vec_mod(A, (mpz_t*)B, c->mn, m);
}

static void ***general_m_tree_alloc(int ell, void *vctx)
{
    general_ctx *c = vctx;
    return rforest_mpz_tree_alloc(ell, c->mn);
}

static void general_m_tree_free(void ***tree, int ell, void *vctx)
{
    general_ctx *c = vctx;
    rforest_mpz_tree_free(tree, ell, c->mn);
}

static void *general_s_alloc(void *vctx)
{
    general_ctx *c = vctx;
    return mpz_vec_alloc_and_init(c->sn);
}

static void general_s_free(void *S, void *vctx)
{
    general_ctx *c = vctx;
    mpz_vec_clear_and_free(S, c->sn);
}

static void general_s_copy(void *dst, const void *src, void *vctx)
{
    general_ctx *c = vctx;
    mpz_vec_set(dst, (mpz_t*)src, c->sn);
}

static void general_s_act(void *C, const void *S, const void *M, void *vctx)
{
    general_ctx *c = vctx;
    mpz_rmatrix_mult(C, (mpz_t*)S, c->rows, (mpz_t*)M, c->dim, c->w);
}

static void general_s_reduce(void *A, const void *B, mpz_t m, void *vctx)
{
    general_ctx *c = vctx;
    mpz_vec_mod(A, (mpz_t*)B, c->sn, m);
}

static void general_s_reduce_hard(void *A, const void *B, mpz_t m, void *vctx)
{
    general_ctx *c = vctx;
    mpz_vec_mod_naive(A, (mpz_t*)B, c->sn, m);
}

static void ***general_s_tree_alloc(int ell, void *vctx)
{
    general_ctx *c = vctx;
    return rforest_mpz_tree_alloc(ell, c->sn);
}

static void general_s_tree_free(void ***tree, int ell, void *vctx)
{
    general_ctx *c = vctx;
    rforest_mpz_tree_free(tree, ell, c->sn);
}

void rforest_ops_general_init(rforest_ops *ops, int dim, int rows)
{
    general_ctx *c = malloc(sizeof(general_ctx));
    c->dim = dim;
    c->rows = rows;
    c->mn = dim * dim;
    c->sn = rows * dim;
    mpz_init(c->w);
    c->eval_w = NULL;
    c->eval_w_cap = 0;

    ops->ctx = c;
    ops->m_alloc = general_m_alloc;
    ops->m_free = general_m_free;
    ops->m_copy = general_m_copy;
    ops->m_set_one = general_m_set_one;
    ops->m_mul = general_m_mul;
    ops->m_eval = general_m_eval;
    ops->m_reduce = general_m_reduce;
    ops->m_tree_alloc = general_m_tree_alloc;
    ops->m_tree_free = general_m_tree_free;
    ops->s_alloc = general_s_alloc;
    ops->s_free = general_s_free;
    ops->s_copy = general_s_copy;
    ops->s_act = general_s_act;
    ops->s_reduce = general_s_reduce;
    ops->s_reduce_hard = general_s_reduce_hard;
    ops->s_tree_alloc = general_s_tree_alloc;
    ops->s_tree_free = general_s_tree_free;
}

void rforest_ops_general_clear(rforest_ops *ops)
{
    general_ctx *c = ops->ctx;
    mpz_clear(c->w);
    if (c->eval_w) mpz_vec_clear_and_free(c->eval_w, c->eval_w_cap);
    free(c);
    ops->ctx = NULL;
}
