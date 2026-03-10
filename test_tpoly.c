#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <gmp.h>
#include "hwmem.h"
#include "hwmpz.h"
#include "rforest.h"
#include "tpoly_ring.h"

static int tests_passed = 0;
static int tests_failed = 0;

static void check(int cond, const char *msg)
{
    if (cond) {
        tests_passed++;
    } else {
        tests_failed++;
        printf("FAIL: %s\n", msg);
    }
}

// Test 1: n=0 (scalar ring)
static void test_scalar(void)
{
    printf("Testing scalar ring (n=0, e=3)...\n");
    tpoly_ring *ring = tpoly_ring_init(0, 3);
    check(ring->nmonomials == 1, "scalar nmonomials == 1");
    check(ring->degree[0] == 0, "scalar degree[0] == 0");

    mpz_t a[1], b[1], c[1], w;
    mpz_init_set_ui(a[0], 7);
    mpz_init_set_ui(b[0], 11);
    mpz_init(c[0]);
    mpz_init(w);

    tpoly_mult_naive(c, a, b, ring, w);
    check(mpz_cmp_ui(c[0], 77) == 0, "scalar 7*11 == 77");

    // Identity
    mpz_t id[1];
    mpz_init(id[0]);
    tpoly_set_one(id, 1, ring);
    tpoly_mult_naive(c, a, id, ring, w);
    check(mpz_cmp_ui(c[0], 7) == 0, "scalar a*1 == a");

    mpz_clear(a[0]); mpz_clear(b[0]); mpz_clear(c[0]); mpz_clear(id[0]); mpz_clear(w);
    tpoly_ring_clear(ring);
}

// Test 2: n=1 (univariate Z[x]/(x^d))
// Compare ring multiply against inflated UTT matrix multiply
static void test_univariate(void)
{
    int d = 4; // Z[x]/(x^4), 4 coefficients
    printf("Testing univariate ring (n=1, e=%d)...\n", d);
    tpoly_ring *ring = tpoly_ring_init(1, d);
    check(ring->nmonomials == d, "univariate nmonomials == d");

    // Check degrees
    for (int i = 0; i < d; i++) {
        check(ring->degree[i] == i, "univariate degree check");
    }

    // a = 1 + 2x + 3x^2 + 4x^3
    // b = 5 + 6x + 7x^2 + 8x^3
    // a*b mod x^4 = (1*5) + (1*6+2*5)x + (1*7+2*6+3*5)x^2 + (1*8+2*7+3*6+4*5)x^3
    //             = 5 + 16x + 34x^2 + 60x^3
    mpz_t a[4], b[4], c[4], w;
    for (int i = 0; i < d; i++) { mpz_init(a[i]); mpz_init(b[i]); mpz_init(c[i]); }
    mpz_init(w);
    mpz_set_ui(a[0], 1); mpz_set_ui(a[1], 2); mpz_set_ui(a[2], 3); mpz_set_ui(a[3], 4);
    mpz_set_ui(b[0], 5); mpz_set_ui(b[1], 6); mpz_set_ui(b[2], 7); mpz_set_ui(b[3], 8);

    tpoly_mult_naive(c, a, b, ring, w);
    check(mpz_cmp_ui(c[0], 5) == 0, "univariate c[0] == 5");
    check(mpz_cmp_ui(c[1], 16) == 0, "univariate c[1] == 16");
    check(mpz_cmp_ui(c[2], 34) == 0, "univariate c[2] == 34");
    check(mpz_cmp_ui(c[3], 60) == 0, "univariate c[3] == 60");

    // Compare with inflated UTT matrix multiply
    // UTT matrix for b = [b0 b1 b2 b3; 0 b0 b1 b2; 0 0 b0 b1; 0 0 0 b0]
    mpz_t Bmat[16], Cmat[4];
    for (int i = 0; i < 16; i++) mpz_init(Bmat[i]);
    for (int i = 0; i < 4; i++) mpz_init(Cmat[i]);
    mpz_matrix_set_zero(Bmat, d);
    for (int i = 0; i < d; i++)
        for (int j = i; j < d; j++)
            mpz_set(Bmat[i * d + j], b[j - i]);

    // Cmat = a * Bmat (row-vector times matrix)
    mpz_row_matrix_mult_naive(Cmat, a, Bmat, d, w);
    for (int i = 0; i < d; i++) {
        check(mpz_cmp(c[i], Cmat[i]) == 0, "univariate matches UTT matrix");
    }

    // Commutativity: a*b == b*a
    mpz_t c2[4];
    for (int i = 0; i < d; i++) mpz_init(c2[i]);
    tpoly_mult_naive(c2, b, a, ring, w);
    for (int i = 0; i < d; i++) {
        check(mpz_cmp(c[i], c2[i]) == 0, "univariate commutativity");
    }

    // Identity
    mpz_t id[4];
    for (int i = 0; i < d; i++) mpz_init(id[i]);
    tpoly_set_one(id, d, ring);
    tpoly_mult_naive(c, a, id, ring, w);
    for (int i = 0; i < d; i++) {
        check(mpz_cmp(c[i], a[i]) == 0, "univariate a*1 == a");
    }

    // Associativity: (a*b)*id == a*(b*id) == a*b
    mpz_t ab[4], ab_id[4], b_id[4], a_bid[4];
    for (int i = 0; i < d; i++) { mpz_init(ab[i]); mpz_init(ab_id[i]); mpz_init(b_id[i]); mpz_init(a_bid[i]); }
    tpoly_mult_naive(ab, a, b, ring, w);
    tpoly_mult_naive(ab_id, ab, id, ring, w);
    tpoly_mult_naive(b_id, b, id, ring, w);
    tpoly_mult_naive(a_bid, a, b_id, ring, w);
    for (int i = 0; i < d; i++) {
        check(mpz_cmp(ab_id[i], ab[i]) == 0, "univariate assoc (a*b)*1");
        check(mpz_cmp(a_bid[i], ab[i]) == 0, "univariate assoc a*(b*1)");
    }

    for (int i = 0; i < d; i++) { mpz_clear(a[i]); mpz_clear(b[i]); mpz_clear(c[i]); mpz_clear(c2[i]); mpz_clear(id[i]); }
    for (int i = 0; i < d; i++) { mpz_clear(ab[i]); mpz_clear(ab_id[i]); mpz_clear(b_id[i]); mpz_clear(a_bid[i]); }
    for (int i = 0; i < 16; i++) mpz_clear(Bmat[i]);
    for (int i = 0; i < 4; i++) mpz_clear(Cmat[i]);
    mpz_clear(w);
    tpoly_ring_clear(ring);
}

// Test 3: n=2 (bivariate Z[x,y]/(x,y)^3)
// Monomials (grlex): 1, x, y, x^2, xy, y^2 (6 monomials)
static void test_bivariate(void)
{
    int nvars = 2, e = 3;
    printf("Testing bivariate ring (n=%d, e=%d)...\n", nvars, e);
    tpoly_ring *ring = tpoly_ring_init(nvars, e);
    check(ring->nmonomials == 6, "bivariate nmonomials == 6");

    // Check that degree-0 has 1 monomial, degree-1 has 2, degree-2 has 3
    int deg_count[3] = {0, 0, 0};
    for (int i = 0; i < 6; i++) deg_count[ring->degree[i]]++;
    check(deg_count[0] == 1, "bivariate 1 degree-0 monomial");
    check(deg_count[1] == 2, "bivariate 2 degree-1 monomials");
    check(deg_count[2] == 3, "bivariate 3 degree-2 monomials");

    // Test identity
    mpz_t a[6], c[6], id[6], w;
    for (int i = 0; i < 6; i++) { mpz_init(a[i]); mpz_init(c[i]); mpz_init(id[i]); }
    mpz_init(w);
    for (int i = 0; i < 6; i++) mpz_set_si(a[i], i + 1);
    tpoly_set_one(id, 6, ring);
    tpoly_mult_naive(c, a, id, ring, w);
    for (int i = 0; i < 6; i++) {
        check(mpz_cmp(c[i], a[i]) == 0, "bivariate a*1 == a");
    }

    // Commutativity
    mpz_t b[6], c2[6];
    for (int i = 0; i < 6; i++) { mpz_init(b[i]); mpz_init(c2[i]); }
    for (int i = 0; i < 6; i++) mpz_set_si(b[i], 6 - i);
    tpoly_mult_naive(c, a, b, ring, w);
    tpoly_mult_naive(c2, b, a, ring, w);
    for (int i = 0; i < 6; i++) {
        check(mpz_cmp(c[i], c2[i]) == 0, "bivariate commutativity");
    }

    // Associativity with a third element
    mpz_t d2[6], ab[6], ab_d[6], bd[6], a_bd[6];
    for (int i = 0; i < 6; i++) { mpz_init(d2[i]); mpz_init(ab[i]); mpz_init(ab_d[i]); mpz_init(bd[i]); mpz_init(a_bd[i]); }
    for (int i = 0; i < 6; i++) mpz_set_si(d2[i], 2*i + 1);
    tpoly_mult_naive(ab, a, b, ring, w);
    tpoly_mult_naive(ab_d, ab, d2, ring, w);
    tpoly_mult_naive(bd, b, d2, ring, w);
    tpoly_mult_naive(a_bd, a, bd, ring, w);
    for (int i = 0; i < 6; i++) {
        check(mpz_cmp(ab_d[i], a_bd[i]) == 0, "bivariate associativity");
    }

    // Compare against inflated 6x6 matrix multiply
    // Build UTT-like matrix from b (ring element acts by convolution)
    // For element b, the matrix M_{ij} = sum over pairs (alpha,beta) with alpha=i, beta maps to j
    // Actually, the matrix representation of multiplication by b is:
    // (a*b)[gamma] = sum_{alpha+beta=gamma} a[alpha] * b[beta]
    // So M[alpha][gamma] = b[beta] where alpha+beta=gamma, i.e. beta=gamma-alpha
    mpz_t Bmat[36], Cmat[6];
    for (int i = 0; i < 36; i++) mpz_init_set_ui(Bmat[i], 0);
    for (int i = 0; i < 6; i++) mpz_init(Cmat[i]);
    // For each output gamma and input alpha, find beta s.t. alpha+beta=gamma
    for (int g = 0; g < 6; g++) {
        int start = ring->conv_offsets[g];
        int end = ring->conv_offsets[g + 1];
        for (int p = start; p < end; p++) {
            int alpha = ring->conv_pairs[p][0];
            int beta = ring->conv_pairs[p][1];
            // M[alpha][gamma] += b[beta]
            mpz_add(Bmat[alpha * 6 + g], Bmat[alpha * 6 + g], b[beta]);
        }
    }
    mpz_row_matrix_mult_naive(Cmat, a, Bmat, 6, w);
    for (int i = 0; i < 6; i++) {
        check(mpz_cmp(c[i], Cmat[i]) == 0, "bivariate matches inflated matrix");
    }

    for (int i = 0; i < 6; i++) { mpz_clear(a[i]); mpz_clear(b[i]); mpz_clear(c[i]); mpz_clear(c2[i]); mpz_clear(id[i]); }
    for (int i = 0; i < 6; i++) { mpz_clear(d2[i]); mpz_clear(ab[i]); mpz_clear(ab_d[i]); mpz_clear(bd[i]); mpz_clear(a_bd[i]); }
    for (int i = 0; i < 36; i++) mpz_clear(Bmat[i]);
    for (int i = 0; i < 6; i++) mpz_clear(Cmat[i]);
    mpz_clear(w);
    tpoly_ring_clear(ring);
}

// Test 4: rmult (row-vector × ring element)
static void test_rmult(void)
{
    int d = 3; // Z[x]/(x^3)
    printf("Testing rmult (n=1, e=%d)...\n", d);
    tpoly_ring *ring = tpoly_ring_init(1, d);

    int r = 2; // 2 rows
    mpz_t A[6], B[3], C[6], w;
    for (int i = 0; i < 6; i++) { mpz_init(A[i]); mpz_init(C[i]); }
    for (int i = 0; i < 3; i++) mpz_init(B[i]);
    mpz_init(w);

    // A = [[1,2,3],[4,5,6]], B = [7,8,9]
    for (int i = 0; i < 6; i++) mpz_set_si(A[i], i + 1);
    mpz_set_si(B[0], 7); mpz_set_si(B[1], 8); mpz_set_si(B[2], 9);

    tpoly_rmult_naive(C, A, r, B, d, ring, w);

    // Row 0: [1,2,3] * [7,8,9] in Z[x]/(x^3) = [7, 8+14, 9+16+21] = [7, 22, 46]
    check(mpz_cmp_ui(C[0], 7) == 0, "rmult row0[0]");
    check(mpz_cmp_ui(C[1], 22) == 0, "rmult row0[1]");
    check(mpz_cmp_ui(C[2], 46) == 0, "rmult row0[2]");

    // Row 1: [4,5,6] * [7,8,9] in Z[x]/(x^3) = [28, 32+35, 36+40+42] = [28, 67, 118]
    check(mpz_cmp_ui(C[3], 28) == 0, "rmult row1[0]");
    check(mpz_cmp_ui(C[4], 67) == 0, "rmult row1[1]");
    check(mpz_cmp_ui(C[5], 118) == 0, "rmult row1[2]");

    for (int i = 0; i < 6; i++) { mpz_clear(A[i]); mpz_clear(C[i]); }
    for (int i = 0; i < 3; i++) mpz_clear(B[i]);
    mpz_clear(w);
    tpoly_ring_clear(ring);
}

// Test 5: eval_si (polynomial evaluation)
static void test_eval_si(void)
{
    printf("Testing eval_si...\n");
    // Z[x]/(x^2), polynomial in k of degree 1: M(k) = [a0 + a1*k, b0 + b1*k]
    tpoly_ring *ring = tpoly_ring_init(1, 2);
    int nm = ring->nmonomials; // 2
    int deg = 1;

    // M has nm*(deg+1) = 4 entries: M[0]=a0, M[1]=b0, M[2]=a1, M[3]=b1
    mpz_t M[4], Y[2], w[2];
    for (int i = 0; i < 4; i++) mpz_init(M[i]);
    for (int i = 0; i < 2; i++) { mpz_init(Y[i]); mpz_init(w[i]); }

    mpz_set_si(M[0], 1); mpz_set_si(M[1], 2);  // constant term: [1, 2]
    mpz_set_si(M[2], 3); mpz_set_si(M[3], 4);  // linear term: [3, 4]

    // Evaluate at k=5: Y = [1+3*5, 2+4*5] = [16, 22]
    tpoly_eval_si(Y, M, nm, deg, 5, w, ring);
    check(mpz_cmp_ui(Y[0], 16) == 0, "eval_si Y[0] == 16");
    check(mpz_cmp_ui(Y[1], 22) == 0, "eval_si Y[1] == 22");

    for (int i = 0; i < 4; i++) mpz_clear(M[i]);
    for (int i = 0; i < 2; i++) { mpz_clear(Y[i]); mpz_clear(w[i]); }
    tpoly_ring_clear(ring);
}

// Test 6: rforest_ops_tpoly construction and basic usage
static void test_ops_construction(void)
{
    printf("Testing rforest_ops_tpoly construction...\n");
    rforest_ops *ops = rforest_ops_tpoly(1, 3);  // Z[x]/(x^3)
    check(ops->msize(42, ops->ctx) == 3, "tpoly ops msize == 3 (ignores d)");

    mpz_t a[3], b[3], c[3], w;
    for (int i = 0; i < 3; i++) { mpz_init(a[i]); mpz_init(b[i]); mpz_init(c[i]); }
    mpz_init(w);

    ops->set_one(a, 3, ops->ctx);
    check(mpz_cmp_ui(a[0], 1) == 0, "ops set_one [0] == 1");
    check(mpz_cmp_ui(a[1], 0) == 0, "ops set_one [1] == 0");
    check(mpz_cmp_ui(a[2], 0) == 0, "ops set_one [2] == 0");

    mpz_set_ui(b[0], 2); mpz_set_ui(b[1], 3); mpz_set_ui(b[2], 4);
    ops->mult(c, a, b, 3, w, ops->ctx);
    check(mpz_cmp_ui(c[0], 2) == 0, "ops 1*b == b [0]");
    check(mpz_cmp_ui(c[1], 3) == 0, "ops 1*b == b [1]");
    check(mpz_cmp_ui(c[2], 4) == 0, "ops 1*b == b [2]");

    for (int i = 0; i < 3; i++) { mpz_clear(a[i]); mpz_clear(b[i]); mpz_clear(c[i]); }
    mpz_clear(w);
    rforest_ops_tpoly_free(ops);
}

// Test 7: FFT vs naive consistency (large entries)
static void test_fft_vs_naive(void)
{
    printf("Testing FFT vs naive consistency...\n");
    hw_mem_init(0);
    hw_mpz_setup();

    int d = 4;
    tpoly_ring *ring = tpoly_ring_init(1, d);

    mpz_t a[4], b[4], c_naive[4], c_fft[4], w;
    gmp_randstate_t rng;
    gmp_randinit_default(rng);
    gmp_randseed_ui(rng, 42);

    for (int i = 0; i < d; i++) {
        mpz_init(a[i]); mpz_init(b[i]);
        mpz_init(c_naive[i]); mpz_init(c_fft[i]);
    }
    mpz_init(w);

    // Generate large random entries (1000+ bits)
    for (int i = 0; i < d; i++) {
        mpz_urandomb(a[i], rng, 2000);
        mpz_urandomb(b[i], rng, 2000);
    }

    tpoly_mult_naive(c_naive, a, b, ring, w);
    tpoly_mult_fft(c_fft, a, b, ring, w);

    for (int i = 0; i < d; i++) {
        check(mpz_cmp(c_naive[i], c_fft[i]) == 0, "FFT vs naive match");
    }

    // Also test rmult FFT vs naive
    int r = 2;
    mpz_t A[8], C_naive[8], C_fft[8];
    for (int i = 0; i < r * d; i++) {
        mpz_init(A[i]); mpz_init(C_naive[i]); mpz_init(C_fft[i]);
        mpz_urandomb(A[i], rng, 2000);
    }
    tpoly_rmult_naive(C_naive, A, r, b, d, ring, w);
    tpoly_rmult_fft(C_fft, A, r, b, d, ring, w);
    for (int i = 0; i < r * d; i++) {
        check(mpz_cmp(C_naive[i], C_fft[i]) == 0, "rmult FFT vs naive match");
    }

    for (int i = 0; i < d; i++) { mpz_clear(a[i]); mpz_clear(b[i]); mpz_clear(c_naive[i]); mpz_clear(c_fft[i]); }
    for (int i = 0; i < r * d; i++) { mpz_clear(A[i]); mpz_clear(C_naive[i]); mpz_clear(C_fft[i]); }
    mpz_clear(w);
    gmp_randclear(rng);
    tpoly_ring_clear(ring);
    hw_mpz_clear();
    hw_mem_clear();
}

// Test 8: Bivariate FFT vs naive
static void test_fft_bivariate(void)
{
    printf("Testing bivariate FFT vs naive...\n");
    hw_mem_init(0);
    hw_mpz_setup();

    tpoly_ring *ring = tpoly_ring_init(2, 3);  // 6 monomials
    int d = ring->nmonomials;

    mpz_t *a = mpz_vec_alloc_and_init(d);
    mpz_t *b = mpz_vec_alloc_and_init(d);
    mpz_t *c_naive = mpz_vec_alloc_and_init(d);
    mpz_t *c_fft = mpz_vec_alloc_and_init(d);
    mpz_t w;
    mpz_init(w);

    gmp_randstate_t rng;
    gmp_randinit_default(rng);
    gmp_randseed_ui(rng, 123);

    for (int i = 0; i < d; i++) {
        mpz_urandomb(a[i], rng, 2000);
        mpz_urandomb(b[i], rng, 2000);
    }

    tpoly_mult_naive(c_naive, a, b, ring, w);
    tpoly_mult_fft(c_fft, a, b, ring, w);

    for (int i = 0; i < d; i++) {
        check(mpz_cmp(c_naive[i], c_fft[i]) == 0, "bivariate FFT vs naive match");
    }

    mpz_vec_clear_and_free(a, d);
    mpz_vec_clear_and_free(b, d);
    mpz_vec_clear_and_free(c_naive, d);
    mpz_vec_clear_and_free(c_fft, d);
    mpz_clear(w);
    gmp_randclear(rng);
    tpoly_ring_clear(ring);
    hw_mpz_clear();
    hw_mem_clear();
}

// Test 9: End-to-end rforest_ex with tpoly ops vs general ops with inflated matrix
// Uses univariate UTT (n=1): Z[x]/(x^d)
// Transition matrix M(k) over the ring: a single ring element (polynomial in k)
// M(k) = (1 + k) + 2*x  (a degree-1 polynomial in k with ring element coefficients)
// This means M[0] = 1 (constant part, degree-0 coeff of ring elt)
//            M[1] = 2 (constant part, degree-1 coeff of ring elt)
//            M[2] = 1 (linear part in k, degree-0 coeff of ring elt)
//            M[3] = 0 (linear part in k, degree-1 coeff of ring elt)
static void test_end_to_end_univariate(void)
{
    printf("Testing end-to-end rforest_ex with UTT ring (n=1, e=2)...\n");
    hw_mem_init(0);
    hw_mpz_setup();

    int d = 2;  // Z[x]/(x^2), dim=2 for both ring and general
    int deg = 1;
    int rows = 1;
    long N = 200;

    // Enumerate primes
    long maxn = 100;
    mpz_t *m = malloc(maxn * sizeof(*m));
    mpz_init_set_ui(m[0], 17);
    long n;
    for (n = 1; n < maxn; n++) {
        mpz_init(m[n]); mpz_nextprime(m[n], m[n-1]);
        if (mpz_cmp_ui(m[n], N) > 0) { mpz_clear(m[n]); break; }
    }

    long *k = malloc(n * sizeof(*k));
    for (long i = 0; i < n; i++) k[i] = mpz_get_ui(m[i]);

    // --- General ops (inflated 2x2 matrix) ---
    // Transition matrix over Z[x]^{2x2}: M(k) = [[1+k, 2], [0, 1+k]]
    // (This is the UTT matrix representation of (1+k) + 2*x in Z[x]/(x^2))
    // Storage layout: M[(i*dim+j)*(deg+1)+k] for entry (i,j) coeff of k^degree
    mpz_t *M_gen = mpz_vec_alloc_and_init(d * d * (deg + 1));
    // (0,0): 1+k → M[0]=1, M[1]=1
    mpz_set_ui(M_gen[0], 1); mpz_set_ui(M_gen[1], 1);
    // (0,1): 2   → M[2]=2, M[3]=0
    mpz_set_ui(M_gen[2], 2); mpz_set_ui(M_gen[3], 0);
    // (1,0): 0   → M[4]=0, M[5]=0
    mpz_set_ui(M_gen[4], 0); mpz_set_ui(M_gen[5], 0);
    // (1,1): 1+k → M[6]=1, M[7]=1
    mpz_set_ui(M_gen[6], 1); mpz_set_ui(M_gen[7], 1);

    mpz_t z_gen;
    mpz_init(z_gen);
    mproduct(z_gen, m, n);

    mpz_t *V_gen = mpz_vec_alloc_and_init(rows * d);
    mpz_set_ui(V_gen[0], 1); mpz_set_ui(V_gen[1], 0);
    mpz_t *A_gen = mpz_vec_alloc_and_init(n * rows * d);

    rforest(A_gen, V_gen, rows, M_gen, deg, d, m, 1, k, n, z_gen, 3);

    // --- Tpoly ops (ring element) ---
    // M(k) = (1+k) + 2*x in Z[x]/(x^2)
    // M has nm*(deg+1) = 2*2 = 4 entries
    // M[0] = 1 (const term, x^0 coeff), M[1] = 2 (const term, x^1 coeff)
    // M[2] = 1 (linear term, x^0 coeff), M[3] = 0 (linear term, x^1 coeff)
    rforest_ops *ops = rforest_ops_tpoly(1, d);
    int nm = ops->msize(d, ops->ctx);  // should be 2

    mpz_t *M_ring = mpz_vec_alloc_and_init(nm * (deg + 1));
    mpz_set_ui(M_ring[0], 1); mpz_set_ui(M_ring[1], 2);  // constant: 1 + 2x
    mpz_set_ui(M_ring[2], 1); mpz_set_ui(M_ring[3], 0);  // linear: 1 + 0x (i.e., k)

    mpz_t z_ring;
    mpz_init(z_ring);
    mproduct(z_ring, m, n);

    // For tpoly, dim = nm = 2 (the ring element size IS the dimension in rforest_ex)
    // Wait: dim should match how V and A are sized. V has rows*dim entries.
    // For the ring case, V has rows*nm entries, so we pass dim=nm.
    // But then msize(nm) for tpoly returns ring->nmonomials which is independent of d...
    // Since msize ignores d for tpoly, this works out.
    mpz_t *V_ring = mpz_vec_alloc_and_init(rows * nm);
    mpz_set_ui(V_ring[0], 1); mpz_set_ui(V_ring[1], 0);
    mpz_t *A_ring = mpz_vec_alloc_and_init(n * rows * nm);

    rforest_ex(A_ring, V_ring, rows, M_ring, deg, nm, m, 1, k, n, z_ring, 3, ops);

    // Compare results
    int match = 1;
    for (long i = 0; i < n; i++) {
        for (int j = 0; j < rows * d; j++) {
            if (mpz_cmp(A_gen[i * rows * d + j], A_ring[i * rows * nm + j]) != 0) {
                match = 0;
                printf("  mismatch at i=%ld j=%d: ", i, j);
                gmp_printf("gen=%Zd ring=%Zd\n", A_gen[i*rows*d+j], A_ring[i*rows*nm+j]);
                break;
            }
        }
        if (!match) break;
    }
    check(match, "end-to-end UTT ring matches general");

    // Cleanup
    mpz_vec_clear_and_free(M_gen, d * d * (deg + 1));
    mpz_vec_clear_and_free(V_gen, rows * d);
    mpz_vec_clear_and_free(A_gen, n * rows * d);
    mpz_clear(z_gen);
    mpz_vec_clear_and_free(M_ring, nm * (deg + 1));
    mpz_vec_clear_and_free(V_ring, rows * nm);
    mpz_vec_clear_and_free(A_ring, n * rows * nm);
    mpz_clear(z_ring);
    free(k);
    for (long i = 0; i < n; i++) mpz_clear(m[i]);
    free(m);
    rforest_ops_tpoly_free(ops);
    hw_mpz_clear();
    hw_mem_clear();
}

int main(void)
{
    test_scalar();
    test_univariate();
    test_bivariate();
    test_rmult();
    test_eval_si();
    test_ops_construction();
    test_fft_vs_naive();
    test_fft_bivariate();
    test_end_to_end_univariate();

    printf("\n%d passed, %d failed\n", tests_passed, tests_failed);
    return tests_failed ? 1 : 0;
}
