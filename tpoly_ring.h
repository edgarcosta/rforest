#ifndef _TPOLY_RING_INCLUDE_
#define _TPOLY_RING_INCLUDE_

#include <gmp.h>
#include "rforest_ops.h"

/*
    Truncated polynomial ring  R = Z[x_1,...,x_n] / (x_1,...,x_n)^e

    Elements have C(n+e-1, n) coefficients, one per monomial of total degree < e.
    Monomials are ordered by graded lexicographic order (grlex): group by total
    degree, then lexicographic within each degree.

    Specializations:
      n=0:          scalar Z                             (1 coefficient)
      n=1, e=d:     Z[x]/(x^d), upper triangular Toeplitz  (d coefficients)
      n=2, e=3:     bivariate truncation                 (6 coefficients)

    Multiplication is truncated multivariate convolution.  A precomputed
    convolution table maps each output monomial gamma to the list of
    (alpha, beta) pairs satisfying alpha + beta = gamma.  This table is
    built once by tpoly_ring_init() and used by both the naive O(pairs)
    loop and the FFT path.

    FFT multiplication (tpoly_mult_fft) forward-transforms all d = C(n+e-1,n)
    coefficients, performs pointwise convolution via zz_mpnfft_poly_tconv(),
    and inverse-transforms.  The dispatch functions (tpoly_mult, tpoly_rmult)
    choose naive vs FFT based on total entry size using the same crossover
    heuristics as the matrix multiply code.
*/

typedef struct {
    int nvars;        /* n: number of variables */
    int trunc;        /* e: truncation order (total degree < e) */
    int nmonomials;   /* C(n+e-1, n): number of stored coefficients */

    int *degree;      /* degree[i] = total degree of i-th monomial (grlex) */

    /* Convolution table for truncated multiplication.
       For output monomial gamma:
         conv_offsets[gamma] .. conv_offsets[gamma+1]-1  index into conv_pairs
         conv_pairs[j] = {alpha_idx, beta_idx}  with alpha + beta = gamma */
    int *conv_offsets;
    int (*conv_pairs)[2];
    int total_pairs;  /* sum of all pair counts */
} tpoly_ring;

/* --- Ring lifecycle --- */

/* Allocate ring, enumerate monomials in grlex order, build convolution table.
   Caller must call tpoly_ring_clear() when done. */
tpoly_ring *tpoly_ring_init(int nvars, int trunc);
void tpoly_ring_clear(tpoly_ring *ring);

/* --- Naive ring operations --- */

/* Set M to the multiplicative identity (1 at degree-0 monomial, 0 elsewhere). */
void tpoly_set_one(mpz_t *M, int d, tpoly_ring *ring);

/* Truncated convolution: c[gamma] = sum_{alpha+beta=gamma} a[alpha]*b[beta].
   a, b, c each have ring->nmonomials entries.  c must not alias a or b. */
void tpoly_mult_naive(mpz_t *c, mpz_t *a, mpz_t *b, tpoly_ring *ring, mpz_t w);

/* Row-vector * ring element.  A, C have r * ring->nmonomials entries,
   B has ring->nmonomials entries.  Each row is convolved independently. */
void tpoly_rmult_naive(mpz_t *C, mpz_t *A, int r, mpz_t *B, int d, tpoly_ring *ring, mpz_t w);

/* Evaluate polynomial ring element at integer x.
   M has nmonomials*(deg+1) entries, Y has nmonomials entries.
   Y[i] = sum_{j=0}^{deg} M[j*nmonomials + i] * x^j.
   w points to deg+1 workspace mpz_t's. */
void tpoly_eval_si(mpz_t *Y, mpz_t *M, int d, int deg, long x, mpz_t *w, tpoly_ring *ring);

/* Uniform modular reduction (soft and hard). */
void tpoly_mod(mpz_t *A, mpz_t *B, long n, mpz_t m, tpoly_ring *ring);
void tpoly_mod_hard(mpz_t *A, mpz_t *B, long n, mpz_t m, tpoly_ring *ring);

/* --- FFT-accelerated operations --- */

/* Same as naive, but uses FFT pointwise convolution for large entries. */
void tpoly_mult_fft(mpz_t *c, mpz_t *a, mpz_t *b, tpoly_ring *ring, mpz_t w);
void tpoly_rmult_fft(mpz_t *C, mpz_t *A, int r, mpz_t *B, int d, tpoly_ring *ring, mpz_t w);

/* --- Dispatch (automatically chooses naive vs FFT) --- */

void tpoly_mult(mpz_t *c, mpz_t *a, mpz_t *b, tpoly_ring *ring, mpz_t w);
void tpoly_rmult(mpz_t *C, mpz_t *A, int r, mpz_t *B, int d, tpoly_ring *ring, mpz_t w);

/* --- rforest_ops integration --- */

/* Initialize an rforest_ops backed by a tpoly_ring.
   Internally allocates the ring Z[x_1,...,x_{nvars}]/(x_1,...,x_{nvars})^trunc.
   Caller must call rforest_ops_tpoly_clear() when done.

   Usage:
     rforest_ops ops;
     rforest_ops_tpoly_init(&ops, nvars, trunc, rows);
     rforest_ex(A_ptrs, V, M, deg, m, kbase, ks, n, z, kappa, &ops);
     rforest_ops_tpoly_clear(&ops);
*/
void rforest_ops_tpoly_init(rforest_ops *ops, int nvars, int trunc, int rows);
void rforest_ops_tpoly_clear(rforest_ops *ops);

#endif
