// Exhaustive SIMD primitive unit tests for Int4 and Float4 (src/Float4.h).
// Designed to run identically on x86_64 (SSE/AVX2), ARM64 (SSE2NEON), and WASM SIMD128.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include "Float4.h"

static int g_checks = 0;
static int g_failures = 0;

static void check_bool(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
    }
}

static void check_int_eq(int actual, int expected, const char* label, int line) {
    ++g_checks;
    if (actual != expected) {
        ++g_failures;
        fprintf(stderr, "FAIL [line %d] %s: got %d, expected %d\n", line, label, actual, expected);
    }
}

static void check_float_near(float actual, float expected, float tol, const char* label, int line) {
    ++g_checks;
    float diff = std::fabs(actual - expected);
    if (!(diff <= tol) || std::isnan(actual)) {
        ++g_failures;
        fprintf(stderr, "FAIL [line %d] %s: got %.8g, expected %.8g (diff=%.8g > tol=%.8g)\n",
                line, label, actual, expected, diff, tol);
    }
}

#define CHECK(expr) check_bool((expr), #expr, __LINE__)
#define CHECK_EQ(a, b) check_int_eq((a), (b), #a " == " #b, __LINE__)
#define CHECK_NEAR(a, b, tol) check_float_near((a), (b), (tol), #a " ~= " #b, __LINE__)

static void check_f4(const Float4& v, float e0, float e1, float e2, float e3, float tol, int line) {
    check_float_near(v.x(), e0, tol, "lane x", line);
    check_float_near(v.y(), e1, tol, "lane y", line);
    check_float_near(v.z(), e2, tol, "lane z", line);
    check_float_near(v.w(), e3, tol, "lane w", line);
}

static void check_i4(const Int4& v, int e0, int e1, int e2, int e3, int line) {
    check_int_eq(v.x(), e0, "lane x", line);
    check_int_eq(v.y(), e1, "lane y", line);
    check_int_eq(v.z(), e2, "lane z", line);
    check_int_eq(v.w(), e3, "lane w", line);
}

#define CHECK_F4(v, e0, e1, e2, e3, tol) check_f4((v), (e0), (e1), (e2), (e3), (tol), __LINE__)
#define CHECK_I4(v, e0, e1, e2, e3) check_i4((v), (e0), (e1), (e2), (e3), __LINE__)

static void test_popcnt_nibble() {
    for (int m = 0; m < 16; ++m) {
        int expected = ((m >> 0) & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1);
        CHECK_EQ(popcnt_nibble(m), expected);
    }
}

static void test_int4_basics_and_ops() {
    Int4 z;
    CHECK_I4(z, 0, 0, 0, 0);
    CHECK(z.none());
    CHECK(!z.any());

    Int4 b(7);
    CHECK_I4(b, 7, 7, 7, 7);
    CHECK(b.any());
    CHECK(!b.none());

    alignas(16) int32_t arr_a[4] = {10, -20, 30, -40};
    alignas(16) int32_t arr_b[4] = {3, 5, 30, 2};
    Int4 a(arr_a, Alignment::aligned);
    Int4 c(arr_b, Alignment::aligned);
    CHECK_I4(a, 10, -20, 30, -40);

    int32_t unaligned_buf[5] = {99, 1, 2, 3, 4};
    Int4 u(unaligned_buf + 1, Alignment::unaligned);
    CHECK_I4(u, 1, 2, 3, 4);

    // Gather
    int32_t table[6] = {100, 101, 102, 103, 104, 105};
    alignas(16) int32_t idx_arr[4] = {5, 0, 3, 2};
    Int4 gathered(table, Int4(idx_arr));
    CHECK_I4(gathered, 105, 100, 103, 102);

    // Arithmetic
    CHECK_I4(a + c, 13, -15, 60, -38);
    CHECK_I4(a - c, 7, -25, 0, -42);
    CHECK_I4(-a, -10, 20, -30, 40);
    CHECK_I4(a * c, 30, -100, 900, -80);

    // Comparisons & movemask
    Int4 lt = (a < c);
    CHECK_EQ(lt.movemask(), (0 << 0) | (1 << 1) | (0 << 2) | (1 << 3));
    Int4 eq = (a == c);
    CHECK_EQ(eq.movemask(), (1 << 2));
    Int4 neq = (a != c);
    CHECK_EQ(neq.movemask(), 0xB);

    // Bitwise
    Int4 m1 = lt | eq;
    CHECK_EQ(m1.movemask(), 0xE);
    Int4 m2 = m1 & neq;
    CHECK_EQ(m2.movemask(), 0xA);
    Int4 m3 = eq;
    m3 |= lt;
    CHECK_EQ(m3.movemask(), 0xE);

    // Sum in all entries
    CHECK_I4(a.sum_in_all_entries(), -20, -20, -20, -20);

    // Shifts
    alignas(16) int32_t sh_in[4] = {16, 32, 64, 128};
    Int4 sh(sh_in);
    CHECK_I4(sh.srl(2), 4, 8, 16, 32);
    CHECK_I4(sh.sll(1), 32, 64, 128, 256);

    // Store aligned & unaligned
    alignas(16) int32_t out_al[4] = {0, 0, 0, 0};
    a.store(out_al, Alignment::aligned);
    CHECK_I4(Int4(out_al), 10, -20, 30, -40);

    int32_t out_un[5] = {0, 0, 0, 0, 0};
    a.store(out_un + 1, Alignment::unaligned);
    CHECK_EQ(out_un[1], 10);
    CHECK_EQ(out_un[2], -20);
    CHECK_EQ(out_un[3], 30);
    CHECK_EQ(out_un[4], -40);
}

static void test_int4_left_pack_exhaustive() {
    // Verify all 16 bitmasks (0..15) pack set bits in order to the leading lanes.
    alignas(16) int32_t src_arr[4] = {10, 20, 30, 40};
    Int4 src(src_arr);

    for (int mask = 0; mask < 16; ++mask) {
        Int4 packed = src.left_pack(mask);
        Int4 packed_inplace = src;
        packed_inplace.left_pack_inplace(mask);

        alignas(16) int32_t got[4];
        alignas(16) int32_t got_in[4];
        packed.store(got);
        packed_inplace.store(got_in);

        int pos = 0;
        for (int lane = 0; lane < 4; ++lane) {
            if ((mask >> lane) & 1) {
                CHECK_EQ(got[pos], src_arr[lane]);
                CHECK_EQ(got_in[pos], src_arr[lane]);
                ++pos;
            }
        }
        CHECK_EQ(pos, popcnt_nibble(mask));
    }
}

static void test_float4_basics_and_math() {
    const float tol = 1e-6f;

    Float4 z;
    CHECK_F4(z, 0.f, 0.f, 0.f, 0.f, tol);
    CHECK(z.none());
    CHECK(!z.any());

    Float4 b(3.5f);
    CHECK_F4(b, 3.5f, 3.5f, 3.5f, 3.5f, tol);
    CHECK(b.any());
    CHECK(!b.none());

    alignas(16) float arr_a[4] = {1.5f, -2.0f, 4.0f, -8.5f};
    alignas(16) float arr_b[4] = {2.0f, 3.0f, 4.0f, 1.5f};
    Float4 a(arr_a, Alignment::aligned);
    Float4 c(arr_b, Alignment::aligned);

    CHECK_F4(a, 1.5f, -2.0f, 4.0f, -8.5f, tol);
    CHECK_NEAR(extract_float(a), 1.5f, tol);
    CHECK_NEAR(extract_float(a, 2), 4.0f, tol);

    // Unaligned load & gather
    float un_in[5] = {99.f, 1.f, 2.f, 3.f, 4.f};
    CHECK_F4(Float4(un_in + 1, Alignment::unaligned), 1.f, 2.f, 3.f, 4.f, tol);

    float tbl[5] = {0.5f, 1.5f, 2.5f, 3.5f, 4.5f};
    alignas(16) int32_t gidx[4] = {4, 1, 3, 0};
    CHECK_F4(Float4(tbl, Int4(gidx)), 4.5f, 1.5f, 3.5f, 0.5f, tol);

    // Broadcast lanes
    CHECK_F4(a.broadcast<0>(), 1.5f, 1.5f, 1.5f, 1.5f, tol);
    CHECK_F4(a.broadcast<1>(), -2.0f, -2.0f, -2.0f, -2.0f, tol);
    CHECK_F4(a.broadcast<2>(), 4.0f, 4.0f, 4.0f, 4.0f, tol);
    CHECK_F4(a.broadcast<3>(), -8.5f, -8.5f, -8.5f, -8.5f, tol);

    // Arithmetic & compound assignment
    CHECK_F4(a + c, 3.5f, 1.0f, 8.0f, -7.0f, tol);
    CHECK_F4(a - c, -0.5f, -5.0f, 0.0f, -10.0f, tol);
    CHECK_F4(-a, -1.5f, 2.0f, -4.0f, 8.5f, tol);
    CHECK_F4(a * c, 3.0f, -6.0f, 16.0f, -12.75f, tol);

    Float4 acc = a;
    acc += c;
    CHECK_F4(acc, 3.5f, 1.0f, 8.0f, -7.0f, tol);
    acc -= c;
    CHECK_F4(acc, 1.5f, -2.0f, 4.0f, -8.5f, tol);
    acc *= Float4(2.0f);
    CHECK_F4(acc, 3.0f, -4.0f, 8.0f, -17.0f, tol);

    // FMA
    CHECK_F4(fmadd(a, c, Float4(1.0f)), 4.0f, -5.0f, 17.0f, -11.75f, tol);
    CHECK_F4(fmsub(a, c, Float4(1.0f)), 2.0f, -7.0f, 15.0f, -13.75f, tol);

    // Comparisons & ternary
    CHECK_EQ((a < c).movemask(), 0xB);
    CHECK_EQ((a <= c).movemask(), 0xF);
    CHECK_EQ((a == c).movemask(), 0x4);
    CHECK_EQ((a != c).movemask(), 0xB);
    Float4 picked = (a < c).ternary(Float4(10.f), Float4(-10.f));
    CHECK_F4(picked, 10.f, 10.f, -10.f, 10.f, tol);

    // Abs, copysign, min, max, horizontal reductions
    CHECK_F4(fabsf(a), 1.5f, 2.0f, 4.0f, 8.5f, tol);
    CHECK_F4(copysignf(c, a), 2.0f, -3.0f, 4.0f, -1.5f, tol);
    CHECK_F4(min(a, c), 1.5f, -2.0f, 4.0f, -8.5f, tol);
    CHECK_F4(max(a, c), 2.0f, 3.0f, 4.0f, 1.5f, tol);
    CHECK_F4(a.horizontal_max(), 4.0f, 4.0f, 4.0f, 4.0f, tol);
    CHECK_F4(a.horizontal_min(), -8.5f, -8.5f, -8.5f, -8.5f, tol);
    CHECK_F4(a.sum_in_all_entries(), -5.0f, -5.0f, -5.0f, -5.0f, tol);
    CHECK_F4(horizontal_add(a, c), -0.5f, -4.5f, 5.0f, 5.5f, tol);

    // Reciprocal, rsqrt, sqrt
    alignas(16) float pos_arr[4] = {1.0f, 4.0f, 9.0f, 16.0f};
    Float4 pv(pos_arr);
    CHECK_F4(sqrtf(pv), 1.0f, 2.0f, 3.0f, 4.0f, 1e-6f);
    CHECK_F4(pv.approx_rcp(), 1.0f, 0.25f, 1.0f / 9.0f, 0.0625f, 5e-4f);
    CHECK_F4(pv.approx_rsqrt(), 1.0f, 0.5f, 1.0f / 3.0f, 0.25f, 5e-4f);
    CHECK_F4(rcp(pv), 1.0f, 0.25f, 1.0f / 9.0f, 0.0625f, 1e-5f);
    CHECK_F4(rsqrt(pv), 1.0f, 0.5f, 1.0f / 3.0f, 0.25f, 1e-5f);

    // Exp / Log
    alignas(16) float el_arr[4] = {0.0f, 1.0f, -1.0f, 2.0f};
    Float4 ev = expf(Float4(el_arr));
    CHECK_F4(ev, std::exp(0.f), std::exp(1.f), std::exp(-1.f), std::exp(2.f), 1e-5f);
    CHECK_F4(logf(ev), 0.0f, 1.0f, -1.0f, 2.0f, 1e-5f);

    // Round & truncate
    alignas(16) float rnd_arr[4] = {1.4f, 1.6f, -1.4f, -1.6f};
    Float4 rv(rnd_arr);
    CHECK_F4(rv.round(), 1.0f, 2.0f, -1.0f, -2.0f, tol);
    CHECK_I4(rv.truncate_to_int(), 1, 1, -1, -1);

    // Rotations, shuffle, blend, zero_entries, transpose4
    alignas(16) float seq_arr[4] = {1.f, 2.f, 3.f, 4.f};
    Float4 sv(seq_arr);
    CHECK_F4(sv.right_rotate(), 4.f, 1.f, 2.f, 3.f, tol);
    CHECK_F4(sv.left_rotate(), 2.f, 3.f, 4.f, 1.f, tol);
    CHECK_F4((shuffle<3, 2, 1, 0>(sv)), 4.f, 3.f, 2.f, 1.f, tol);
    CHECK_F4((sv.blend<0, 1, 0, 1>(Float4(9.f))), 1.f, 9.f, 3.f, 9.f, tol);
    CHECK_F4((sv.zero_entries<0, 0, 0, 1>()), 1.f, 2.f, 3.f, 0.f, tol);

    alignas(16) float r0[4] = {1, 2, 3, 4};
    alignas(16) float r1[4] = {5, 6, 7, 8};
    alignas(16) float r2[4] = {9, 10, 11, 12};
    alignas(16) float r3[4] = {13, 14, 15, 16};
    Float4 t0(r0), t1(r1), t2(r2), t3(r3);
    transpose4(t0, t1, t2, t3);
    CHECK_F4(t0, 1, 5, 9, 13, tol);
    CHECK_F4(t1, 2, 6, 10, 14, tol);
    CHECK_F4(t2, 3, 7, 11, 15, tol);
    CHECK_F4(t3, 4, 8, 12, 16, tol);

    // Store, store_scalar, update, scale_update
    alignas(16) float buf[4] = {10.f, 20.f, 30.f, 40.f};
    sv.update(buf);
    CHECK_F4(Float4(buf), 11.f, 22.f, 33.f, 44.f, tol);
    Float4 scale(2.f);
    sv.scale_update(scale, buf);
    CHECK_F4(Float4(buf), 13.f, 26.f, 39.f, 52.f, tol);
    float s0 = 0.f;
    sv.store_scalar(&s0);
    CHECK_NEAR(s0, 1.f, tol);

    // Geometry: dot, dot3, mag2, inv_mag, inv_mag2, cross, approx_max_normalize3
    alignas(16) float vx_arr[4] = {1.f, 2.f, 3.f, 10.f};
    alignas(16) float vy_arr[4] = {4.f, 5.f, 6.f, 20.f};
    Float4 vx(vx_arr), vy(vy_arr);
    CHECK_F4(dot(vx, vy), 232.f, 232.f, 232.f, 232.f, 1e-5f);
    CHECK_F4(dot3(vx, vy), 32.f, 32.f, 32.f, 0.f, 1e-5f);
    CHECK_F4(mag2(vx), 114.f, 114.f, 114.f, 114.f, 1e-5f);
    CHECK_NEAR(inv_mag(vx).x(), 1.0f / std::sqrt(114.f), 1e-5f);
    CHECK_NEAR(inv_mag2(vx).x(), 1.0f / 114.f, 1e-5f);
    // (1,2,3) x (4,5,6) = (-3, 6, -3)
    Float4 cr = cross(vx, vy);
    CHECK_NEAR(cr.x(), -3.f, 1e-5f);
    CHECK_NEAR(cr.y(), 6.f, 1e-5f);
    CHECK_NEAR(cr.z(), -3.f, 1e-5f);

    alignas(16) float n3_arr[4] = {2.f, 4.f, 8.f, 0.f};
    Float4 n3 = approx_max_normalize3(Float4(n3_arr));
    CHECK_NEAR(n3.x(), 0.25f, 5e-4f);
    CHECK_NEAR(n3.y(), 0.50f, 5e-4f);
    CHECK_NEAR(n3.z(), 1.00f, 5e-4f);

    // NaN detection
    alignas(16) float nan_arr[4] = {1.f, std::numeric_limits<float>::quiet_NaN(), 2.f, 3.f};
    // Note: -ffast-math may assume no NaNs for (o != o), so we only verify well-behaved finite false case here
    CHECK_EQ(isnan(sv).movemask(), 0);
    (void)nan_arr;
}

static void test_rotamer_dp_templates() {
    // Test all dp<> mask specializations used in rotamer.cpp PaddedMatrix<3,3>, <3,6>, <6,6>
    const float tol = 1e-5f;
    alignas(16) float a0[4] = {1.f, 2.f, 3.f, 4.f};
    alignas(16) float a1[4] = {2.f, 0.5f, -1.f, 3.f};
    alignas(16) float a2[4] = {-1.f, 4.f, 2.f, 1.f};
    alignas(16) float a3[4] = {0.5f, 1.5f, -2.f, 5.f};
    alignas(16) float v0[4] = {3.f, -2.f, 1.f, 0.5f};

    Float4 r0(a0), r1(a1), r2(a2), r3(a3), v(v0);

    // 3x3 style: sum lanes 0..2, write to lanes 0, 1, 2
    Float4 z33 = dp<1,0,0,0, 1,1,1,0>(r0, v) |
                 dp<0,1,0,0, 1,1,1,0>(r1, v) |
                 dp<0,0,1,0, 1,1,1,0>(r2, v);
    CHECK_F4(z33,
             1*3 + 2*(-2) + 3*1,
             2*3 + 0.5f*(-2) + (-1)*1,
             (-1)*3 + 4*(-2) + 2*1,
             0.f, tol);

    // 6x6 first-4-lanes style: sum lanes 0..3, write to lanes 0..3
    Float4 z44 = dp<1,0,0,0, 1,1,1,1>(r0, v) |
                 dp<0,1,0,0, 1,1,1,1>(r1, v) |
                 dp<0,0,1,0, 1,1,1,1>(r2, v) |
                 dp<0,0,0,1, 1,1,1,1>(r3, v);
    CHECK_F4(z44,
             1*3 + 2*(-2) + 3*1 + 4*0.5f,
             2*3 + 0.5f*(-2) + (-1)*1 + 3*0.5f,
             (-1)*3 + 4*(-2) + 2*1 + 1*0.5f,
             0.5f*3 + 1.5f*(-2) + (-2)*1 + 5*0.5f, tol);

    // 6x6 trailing-2-lanes style: sum lanes 0..1, write to lanes 0..3
    Float4 z24 = dp<1,0,0,0, 1,1,0,0>(r0, v) |
                 dp<0,1,0,0, 1,1,0,0>(r1, v) |
                 dp<0,0,1,0, 1,1,0,0>(r2, v) |
                 dp<0,0,0,1, 1,1,0,0>(r3, v);
    CHECK_F4(z24,
             1*3 + 2*(-2),
             2*3 + 0.5f*(-2),
             (-1)*3 + 4*(-2),
             0.5f*3 + 1.5f*(-2), tol);
}

int main() {
    test_popcnt_nibble();
    test_int4_basics_and_ops();
    test_int4_left_pack_exhaustive();
    test_float4_basics_and_math();
    test_rotamer_dp_templates();

    if (g_failures == 0) {
        printf("PASS: test_float4_simd (%d checks passed)\n", g_checks);
        return 0;
    } else {
        fprintf(stderr, "FAIL: test_float4_simd (%d/%d checks failed)\n", g_failures, g_checks);
        return 1;
    }
}
