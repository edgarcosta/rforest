#include <stdlib.h>
#include "hwmpz.h"
#include "rforest_ops.h"

typedef struct { int dim; int rows; } general_ctx;

static void general_m_set_one(mpz_t *M, void *ctx)
{
    general_ctx *c = (general_ctx *)ctx;
    mpz_matrix_set_one(M, c->dim);
}

static void general_m_mul(mpz_t *C, mpz_t *A, mpz_t *B, mpz_t w, void *ctx)
{
    general_ctx *c = (general_ctx *)ctx;
    mpz_matrix_mult(C, A, B, c->dim, w);
}

static void general_m_eval(mpz_t *Y, mpz_t *M, int deg, long x, mpz_t *w, void *ctx)
{
    general_ctx *c = (general_ctx *)ctx;
    mpz_poly_matrix_eval_si(Y, M, c->dim, deg, x, w);
}

static void general_m_reduce(mpz_t *A, mpz_t *B, mpz_t m, void *ctx)
{
    general_ctx *c = (general_ctx *)ctx;
    mpz_vec_mod(A, B, c->dim * c->dim, m);
}

static void general_s_act(mpz_t *C, mpz_t *S, mpz_t *M, mpz_t w, void *ctx)
{
    general_ctx *c = (general_ctx *)ctx;
    mpz_rmatrix_mult(C, S, c->rows, M, c->dim, w);
}

static void general_s_reduce(mpz_t *A, mpz_t *B, mpz_t m, void *ctx)
{
    general_ctx *c = (general_ctx *)ctx;
    mpz_vec_mod(A, B, c->rows * c->dim, m);
}

static void general_s_reduce_hard(mpz_t *A, mpz_t *B, mpz_t m, void *ctx)
{
    general_ctx *c = (general_ctx *)ctx;
    mpz_vec_mod_naive(A, B, c->rows * c->dim, m);
}

void rforest_ops_general_init(rforest_ops *ops, int dim, int rows)
{
    general_ctx *c = malloc(sizeof(general_ctx));
    c->dim = dim;
    c->rows = rows;
    ops->ctx = c;
    ops->m_len = dim * dim;
    ops->s_len = rows * dim;
    ops->m_set_one = general_m_set_one;
    ops->m_mul = general_m_mul;
    ops->m_eval = general_m_eval;
    ops->m_reduce = general_m_reduce;
    ops->s_act = general_s_act;
    ops->s_reduce = general_s_reduce;
    ops->s_reduce_hard = general_s_reduce_hard;
}

void rforest_ops_general_clear(rforest_ops *ops)
{
    free(ops->ctx);
    ops->ctx = NULL;
}
