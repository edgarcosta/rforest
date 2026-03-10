#include "hwmpz.h"
#include "rforest_ops.h"

static int general_msize(int d, void *ctx) { (void)ctx; return d * d; }

static void general_set_one(mpz_t *M, int d, void *ctx) { (void)ctx; mpz_matrix_set_one(M, d); }

static void general_mult(mpz_t *C, mpz_t *A, mpz_t *B, int d, mpz_t w, void *ctx)
{
    (void)ctx;
    mpz_matrix_mult(C, A, B, d, w);
}

static void general_rmult(mpz_t *C, mpz_t *A, int r, mpz_t *B, int d, mpz_t w, void *ctx)
{
    (void)ctx;
    mpz_rmatrix_mult(C, A, r, B, d, w);
}

static void general_eval_si(mpz_t *Y, mpz_t *M, int d, int deg, long x, mpz_t *w, void *ctx)
{
    (void)ctx;
    mpz_poly_matrix_eval_si(Y, M, d, deg, x, w);
}

static void general_mod(mpz_t *A, mpz_t *B, long n, mpz_t m, void *ctx)
{
    (void)ctx;
    mpz_vec_mod(A, B, n, m);
}

static void general_mod_hard(mpz_t *A, mpz_t *B, long n, mpz_t m, void *ctx)
{
    (void)ctx;
    mpz_vec_mod_naive(A, B, n, m);
}

const rforest_ops rforest_ops_general = {
    .ctx = NULL,
    .msize = general_msize,
    .set_one = general_set_one,
    .mult = general_mult,
    .rmult = general_rmult,
    .eval_si = general_eval_si,
    .mod = general_mod,
    .mod_hard = general_mod_hard,
};
