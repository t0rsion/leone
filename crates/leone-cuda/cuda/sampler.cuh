#include <cub/block/block_radix_sort.cuh>
/* Correctly rounded exponential function for binary64 values.

Copyright (c) 2022-2026 Alexei Sibidanov <sibid@uvic.ca>.

This file is part of the CORE-MATH project
(https://core-math.gitlabpages.inria.fr/).

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

// Ports sampler/cr_exp.rs. Explicit RN intrinsics preserve every host rounding point.
namespace leone_sampler {
using U64 = unsigned long long;
__device__ double bits(U64 x) { return __longlong_as_double(x); }
__device__ U64 raw(double x) { return __double_as_longlong(x); }
__constant__ U64 DB[21][3] = {
    {0xc038f80e06f3a04cULL, 0x3fff80aafa92b498ULL, 0xb95191595b7e88edULL},
    {0xc01daf3afee51991ULL, 0x3ff39c6240f78d70ULL, 0xb962b74a3833bf10ULL},
    {0xbfd07e05e6e03b83ULL, 0x3ff8bb0d03b36f1cULL, 0x3c9ffffffffffffeULL},
    {0xbfbdaf693d64fadaULL, 0x3ffc7f14af0a08ebULL, 0xb932aa7e4ef70195ULL},
    {0xbfba8f783d749a8fULL, 0x3ffcd8abd4de5c33ULL, 0x3c9fffffffffffffULL},
    {0xbf940a990279c2c0ULL, 0x3fff613a44b93cdcULL, 0x3c9ffffffffffffdULL},
    {0xbf2a2fefefd580dfULL, 0x3ffffe5d0bb7eabfULL, 0x39081905a57d6a44ULL},
    {0xbf1664716b68a409ULL, 0x3fffff4cde6a0bfbULL, 0xbc9fffffffffffffULL},
    {0xbe30401ae48409b5ULL, 0x3feffffffdf7fca3ULL, 0x3c8fffffffffffffULL},
    {0xbe1ff171507f8ba5ULL, 0x3fefffffff007475ULL, 0x3c8fffffffffffffULL},
    {0xbe185e60704a3a9cULL, 0x3fefffffff3d0cfdULL, 0xbc8fffffffffffffULL},
    {0xbe04bd46601ae1efULL, 0x3fefffffffad0ae7ULL, 0xbc8fffffffffffffULL},
    {0x3ca0000000000000ULL, 0x3ff0000000000001ULL, 0xbc9fffffffffffffULL},
    {0x3dbffff7fffe0001ULL, 0x3ff000000001ffffULL, 0x3c9fffffffffffffULL},
    {0x3dd8cd99fffb319cULL, 0x3ff0000000063367ULL, 0xbc9fffffffffffffULL},
    {0x3e0413f33fe6ce07ULL, 0x3ff00000002827e7ULL, 0xbc9fffffffffffffULL},
    {0x3e1f8e165f8388f7ULL, 0x3ff00000007e3859ULL, 0x3c9fffffffffffffULL},
    {0x3eb282aae3169ee7ULL, 0x3ff00001282ab8e7ULL, 0xbc9fffffffffffffULL},
    {0x3ebe5ba92aa9b1efULL, 0x3ff00001e5baaf77ULL, 0x3c9ffffffffffffeULL},
    {0x3f76a4d1af9cc989ULL, 0x3ff016b4df3299d7ULL, 0x3c9ffffffffffffeULL},
    {0x3ffaca7ae8da5a7bULL, 0x3ff557d4acd7e557ULL, 0xbc9fffffffffffffULL},
};
__constant__ U64 T0[64][2] = {
    {0x0000000000000000ULL, 0x3ff0000000000000ULL},
    {0xbc719083535b085cULL, 0x3ff02c9a3e778061ULL},
    {0x3c8d73e2a475b466ULL, 0x3ff059b0d3158574ULL},
    {0x3c6186be4bb284fdULL, 0x3ff0874518759bc8ULL},
    {0x3c98a62e4adc610bULL, 0x3ff0b5586cf9890fULL},
    {0x3c403a1727c57b55ULL, 0x3ff0e3ec32d3d1a2ULL},
    {0xbc96c51039449b3aULL, 0x3ff11301d0125b51ULL},
    {0xbc932fbf9af1369eULL, 0x3ff1429aaea92de0ULL},
    {0xbc819041b9d78a76ULL, 0x3ff172b83c7d517bULL},
    {0x3c8e5b4c7b4968e4ULL, 0x3ff1a35beb6fcb75ULL},
    {0x3c9e016e00a2643cULL, 0x3ff1d4873168b9aaULL},
    {0x3c8dc775814a8496ULL, 0x3ff2063b88628cd6ULL},
    {0x3c99b07eb6c70572ULL, 0x3ff2387a6e756238ULL},
    {0x3c82bd339940e9daULL, 0x3ff26b4565e27cddULL},
    {0x3c8612e8afad1255ULL, 0x3ff29e9df51fdee1ULL},
    {0x3c90024754db41d4ULL, 0x3ff2d285a6e4030bULL},
    {0x3c86f46ad23182e4ULL, 0x3ff306fe0a31b715ULL},
    {0x3c932721843659a6ULL, 0x3ff33c08b26416ffULL},
    {0xbc963aeabf42eae0ULL, 0x3ff371a7373aa9cbULL},
    {0xbc75e436d661f5dbULL, 0x3ff3a7db34e59ff7ULL},
    {0x3c8ada0911f09ebaULL, 0x3ff3dea64c123422ULL},
    {0xbc5ef3691c309278ULL, 0x3ff4160a21f72e2aULL},
    {0x3c489b7a04ef80d0ULL, 0x3ff44e086061892dULL},
    {0x3c73c1a3b69062f0ULL, 0x3ff486a2b5c13cd0ULL},
    {0x3c7d4397afec42e2ULL, 0x3ff4bfdad5362a27ULL},
    {0xbc94b309d25957e3ULL, 0x3ff4f9b2769d2ca7ULL},
    {0xbc807abe1db13cabULL, 0x3ff5342b569d4f82ULL},
    {0x3c99bb2c011d93acULL, 0x3ff56f4736b527daULL},
    {0x3c96324c054647acULL, 0x3ff5ab07dd485429ULL},
    {0x3c9ba6f93080e65eULL, 0x3ff5e76f15ad2148ULL},
    {0xbc9383c17e40b497ULL, 0x3ff6247eb03a5585ULL},
    {0xbc9bb60987591c34ULL, 0x3ff6623882552225ULL},
    {0xbc9bdd3413b26456ULL, 0x3ff6a09e667f3bcdULL},
    {0xbc6bbe3a683c88aaULL, 0x3ff6dfb23c651a2fULL},
    {0xbc816e4786887a9aULL, 0x3ff71f75e8ec5f74ULL},
    {0xbc90245957316dd4ULL, 0x3ff75feb564267c9ULL},
    {0xbc841577ee049930ULL, 0x3ff7a11473eb0187ULL},
    {0x3c705d02ba15797eULL, 0x3ff7e2f336cf4e62ULL},
    {0xbc9d4c1dd41532d8ULL, 0x3ff82589994cce13ULL},
    {0xbc9fc6f89bd4f6baULL, 0x3ff868d99b4492edULL},
    {0x3c96e9f156864b29ULL, 0x3ff8ace5422aa0dbULL},
    {0x3c85cc13a2e3976fULL, 0x3ff8f1ae99157736ULL},
    {0xbc675fc781b57ebcULL, 0x3ff93737b0cdc5e5ULL},
    {0xbc9d185b7c1b85d0ULL, 0x3ff97d829fde4e50ULL},
    {0x3c7c7c46b071f2beULL, 0x3ff9c49182a3f090ULL},
    {0xbc9359495d1cd532ULL, 0x3ffa0c667b5de565ULL},
    {0xbc9d2f6edb8d41e3ULL, 0x3ffa5503b23e255dULL},
    {0x3c90fac90ef7fd32ULL, 0x3ffa9e6b5579fdbfULL},
    {0x3c97a1cd345dcc82ULL, 0x3ffae89f995ad3adULL},
    {0xbc62805e3084d708ULL, 0x3ffb33a2b84f15fbULL},
    {0xbc75584f7e54ac3bULL, 0x3ffb7f76f2fb5e47ULL},
    {0x3c823dd07a2d9e84ULL, 0x3ffbcc1e904bc1d2ULL},
    {0x3c811065895048deULL, 0x3ffc199bdd85529cULL},
    {0x3c92884dff483cadULL, 0x3ffc67f12e57d14bULL},
    {0x3c7503cbd1e949d9ULL, 0x3ffcb720dcef9069ULL},
    {0xbc9cbc3743797a9cULL, 0x3ffd072d4a07897cULL},
    {0x3c82ed02d75b3706ULL, 0x3ffd5818dcfba487ULL},
    {0x3c9c2300696db533ULL, 0x3ffda9e603db3285ULL},
    {0xbc91a5cd4f184b5cULL, 0x3ffdfc97337b9b5fULL},
    {0x3c839e8980a9cc90ULL, 0x3ffe502ee78b3ff6ULL},
    {0xbc9e9c23179c2894ULL, 0x3ffea4afa2a490daULL},
    {0x3c9dc7f486a4b6b1ULL, 0x3ffefa1bee615a27ULL},
    {0x3c99d3e12dd8a18dULL, 0x3fff50765b6e4540ULL},
    {0x3c874853f3a5931fULL, 0x3fffa7c1819e90d8ULL},
};
__constant__ U64 T1[64][2] = {
    {0x0000000000000000ULL, 0x3ff0000000000000ULL},
    {0x3c9ae8e38c59c72cULL, 0x3ff000b175effdc7ULL},
    {0xbc57b5d0d58ea8f4ULL, 0x3ff00162f3904052ULL},
    {0x3c94115cb6b16a8dULL, 0x3ff0021478e11ce6ULL},
    {0xbc8d7c96f201bb2eULL, 0x3ff002c605e2e8cfULL},
    {0x3c984711d4c35ea0ULL, 0x3ff003779a95f959ULL},
    {0xbc80484245243778ULL, 0x3ff0042936faa3d8ULL},
    {0xbc94b237da2025faULL, 0x3ff004dadb113da0ULL},
    {0xbc75e00e62d6b30eULL, 0x3ff0058c86da1c0aULL},
    {0x3c9a1d6cedbb9480ULL, 0x3ff0063e3a559473ULL},
    {0xbc94acf197a00141ULL, 0x3ff006eff583fc3dULL},
    {0xbc6eaf2ea42391a6ULL, 0x3ff007a1b865a8caULL},
    {0x3c7da93f90835f7aULL, 0x3ff0085382faef83ULL},
    {0xbc86a79084ab0937ULL, 0x3ff00905554425d4ULL},
    {0x3c986364f8fbe8f8ULL, 0x3ff009b72f41a12bULL},
    {0xbc882e8e14e3110bULL, 0x3ff00a6910f3b6fdULL},
    {0xbc84f6b2a7609f72ULL, 0x3ff00b1afa5abcbfULL},
    {0xbc7e1a258ea8f71aULL, 0x3ff00bcceb7707ecULL},
    {0x3c74362ca5bc26f2ULL, 0x3ff00c7ee448ee02ULL},
    {0x3c9095a56c919d02ULL, 0x3ff00d30e4d0c483ULL},
    {0xbc6406ac4e81a646ULL, 0x3ff00de2ed0ee0f5ULL},
    {0x3c9b5a6902767e08ULL, 0x3ff00e94fd0398e0ULL},
    {0xbc991b2060859320ULL, 0x3ff00f4714af41d3ULL},
    {0x3c8427068ab22306ULL, 0x3ff00ff93412315cULL},
    {0x3c9c1d0660524e08ULL, 0x3ff010ab5b2cbd11ULL},
    {0xbc9e7bdfb3204be8ULL, 0x3ff0115d89ff3a8bULL},
    {0x3c8843aa8b9cbbc6ULL, 0x3ff0120fc089ff63ULL},
    {0xbc734104ee7edae8ULL, 0x3ff012c1fecd613bULL},
    {0xbc72b6aeb6176892ULL, 0x3ff0137444c9b5b5ULL},
    {0x3c7a8cd33b8a1bb3ULL, 0x3ff01426927f5278ULL},
    {0x3c72edc08e5da99aULL, 0x3ff014d8e7ee8d2fULL},
    {0x3c857ba2dc7e0c72ULL, 0x3ff0158b4517bb88ULL},
    {0x3c9b61299ab8cdb8ULL, 0x3ff0163da9fb3335ULL},
    {0xbc990565902c5f43ULL, 0x3ff016f0169949edULL},
    {0x3c870fc41c5c2d54ULL, 0x3ff017a28af25567ULL},
    {0x3c94b9a6e145d76cULL, 0x3ff018550706ab62ULL},
    {0xbc7008eff5142bfaULL, 0x3ff019078ad6a19fULL},
    {0xbc977669f033c7deULL, 0x3ff019ba16628de2ULL},
    {0xbc909bb78eeead0aULL, 0x3ff01a6ca9aac5f3ULL},
    {0x3c9371231477ece4ULL, 0x3ff01b1f44af9f9eULL},
    {0x3c75e7626621eb5aULL, 0x3ff01bd1e77170b4ULL},
    {0xbc9bc72b100828a4ULL, 0x3ff01c8491f08f08ULL},
    {0xbc6ce39cbbab8bbeULL, 0x3ff01d37442d5070ULL},
    {0x3c816996709da2e5ULL, 0x3ff01de9fe280ac8ULL},
    {0xbc8c11f5239bf536ULL, 0x3ff01e9cbfe113efULL},
    {0x3c8e1d4eb5edc6b4ULL, 0x3ff01f4f8958c1c6ULL},
    {0xbc9afb99946ee3f0ULL, 0x3ff020025a8f6a35ULL},
    {0xbc98f06d8a148a32ULL, 0x3ff020b533856324ULL},
    {0xbc82bf310fc54eb8ULL, 0x3ff02168143b0281ULL},
    {0xbc9c95a035eb4177ULL, 0x3ff0221afcb09e3eULL},
    {0xbc9491793e46834cULL, 0x3ff022cdece68c4fULL},
    {0xbc73e8d0d9c4908fULL, 0x3ff02380e4dd22adULL},
    {0xbc9314aa16278aa4ULL, 0x3ff02433e494b755ULL},
    {0x3c848daf888e9650ULL, 0x3ff024e6ec0da046ULL},
    {0x3c856dc8046821f4ULL, 0x3ff02599fb483385ULL},
    {0x3c945b42356b9d46ULL, 0x3ff0264d1244c719ULL},
    {0xbc7082ef51b61d7eULL, 0x3ff027003103b10eULL},
    {0x3c72106ed0920a32ULL, 0x3ff027b357854772ULL},
    {0xbc9fd4cf26ea5d11ULL, 0x3ff0286685c9e059ULL},
    {0xbc909f8775e78085ULL, 0x3ff02919bbd1d1d8ULL},
    {0x3c564cbba902ca25ULL, 0x3ff029ccf99d720aULL},
    {0x3c94383ef231d208ULL, 0x3ff02a803f2d170dULL},
    {0x3c94a47a505b3a46ULL, 0x3ff02b338c811703ULL},
    {0x3c9e47120223467fULL, 0x3ff02be6e199c811ULL},
};
__constant__ U64 CH[7][2] = {
    {0x3ff0000000000000ULL, 0x0000000000000000ULL},
    {0x3fe0000000000000ULL, 0x39c712f72ecec2cfULL},
    {0x3fc5555555555555ULL, 0x3c65555555554d07ULL},
    {0x3fa5555555555555ULL, 0x3c455194d28275daULL},
    {0x3f81111111111111ULL, 0x3c012faa0e1c0f7bULL},
    {0x3f56c16c16da6973ULL, 0xbbf4ba45ab25d2a3ULL},
    {0x3f2a01a019eb7f31ULL, 0xbbc9091d845ecd36ULL},
};
__device__ double SCALE() { return bits(0x40b71547652b82feULL); }
__device__ double L2H() { return bits(0x3f262e42ff000000ULL); }
__device__ double L2L() { return bits(0x3d0718432a1b0e26ULL); }
__device__ double L2LL() { return bits(0x3999ff0342542fc3ULL); }
constexpr U64 FRACTION = (1ULL << 52) - 1;
struct DD { double h, l; };
__device__ DD fast_two_sum(double x, double y) {
    double sum = __dadd_rn(x, y);
    double z = __dsub_rn(sum, x);
    return {sum, __dsub_rn(y, z)};
}
__device__ DD fast_sum(double xh, double xl, double yh, double yl) {
    DD s = fast_two_sum(xh, yh);
    return {s.h, __dadd_rn(__dadd_rn(xl, yl), s.l)};
}
__device__ DD mul_dd(double xh, double xl, double ch, double cl) {
    double high = __dmul_rn(ch, xh);
    return {high, __dadd_rn(__dadd_rn(__dmul_rn(ch, xl), __dmul_rn(cl, xh)),
                           __fma_rn(ch, xh, -high))};
}
__device__ DD fast_fma_dw(double ah, double al, double bh, double bl,
                         double ch, double cl) {
    double dh = __fma_rn(ah, bh, ch);
    double t = __dsub_rn(ch, dh);
    double e = __fma_rn(ah, bh, t);
    double f = __dadd_rn(e, cl);
    double g = __dadd_rn(__dmul_rn(ah, bl), f);
    return {dh, __dadd_rn(__dmul_rn(al, bh), g)};
}
__device__ DD polynomial_dd(double xh, double xl) {
    DD c = {bits(CH[6][0]), bits(CH[6][1])};
    for (int i = 5; i >= 0; --i)
        c = fast_fma_dw(xh, xl, c.h, c.l, bits(CH[i][0]), bits(CH[i][1]));
    return c;
}
__device__ double scale_exponent(double x, long long exponent) {
    return bits(raw(x) + (static_cast<U64>(exponent) << 52));
}
__device__ __noinline__ double exp_database(double x, double fallback) {
    int a = 0, b = 21;
    while (a + 1 < b) {
        int middle = (a + b) / 2;
        if (x < bits(DB[middle][0])) b = middle;
        else a = middle;
    }
    return x == bits(DB[a][0]) ? __dadd_rn(bits(DB[a][1]), bits(DB[a][2])) : fallback;
}
struct Reduction { double t; long long ie; double th, tl; };
__device__ Reduction reduction(double x) {
    double t = rint(__dmul_rn(x, SCALE()));
    long long jt = static_cast<long long>(t);
    int i0 = (jt >> 6) & 0x3f, i1 = jt & 0x3f;
    DD v = mul_dd(bits(T0[i0][1]), bits(T0[i0][0]), bits(T1[i1][1]), bits(T1[i1][0]));
    return {t, jt >> 12, v.h, v.l};
}
__device__ double accurate_scale(double x, long long ie, double fh, double fl) {
    if (raw(x) > 0xc086232bdd7abcd2ULL) {
        double offset = bits(static_cast<U64>(1 - ie) << 52);
        DD v = fast_two_sum(offset, fh);
        fl = __dadd_rn(fl, v.l);
        return bits(raw(__dadd_rn(v.h, fl)) & FRACTION);
    }
    DD v = fast_two_sum(fh, fl);
    U64 d = (raw(v.l) + 4) & FRACTION;
    if (d <= 4) v.h = exp_database(x, v.h);
    return scale_exponent(v.h, ie);
}
__device__ __noinline__ double exp_accurate(double x) {
    Reduction r = reduction(x);
    double dx = __dsub_rn(x, __dmul_rn(L2H(), r.t));
    double dxl = __dmul_rn(L2L(), r.t);
    double dxll = __dadd_rn(__dmul_rn(L2LL(), r.t), __fma_rn(L2L(), r.t, -dxl));
    DD d = fast_two_sum(dx, dxl);
    d.l = __dadd_rn(d.l, dxll);
    DD f = polynomial_dd(d.h, d.l);
    f = mul_dd(d.h, d.l, f.h, f.l);
    f = mul_dd(f.h, f.l, r.th, r.tl);
    f = fast_sum(r.th, r.tl, f.h, f.l);
    return accurate_scale(x, r.ie, f.h, f.l);
}
__device__ double fast_scale(double x, long long ie, double fh, double fl) {
    bool subnormal = raw(x) > 0xc086232bdd7abcd2ULL;
    if (subnormal) {
        double offset = bits(static_cast<U64>(1 - ie) << 52);
        DD v = fast_two_sum(offset, fh);
        fh = v.h;
        fl = __dadd_rn(fl, v.l);
    }
    double eps = 1.64e-19;
    double upper = __dadd_rn(fh, __dadd_rn(fl, eps));
    double lower = __dadd_rn(fh, __dsub_rn(fl, eps));
    if (upper != lower) return exp_accurate(x);
    return subnormal ? bits(raw(lower) & FRACTION) : scale_exponent(lower, ie);
}
__device__ double cr_exp(double x) {
    U64 magnitude = raw(x) & (UINT64_MAX >> 1);
    if (magnitude <= 0x3c90000000000000ULL) return __dadd_rn(1.0, x);
    if (magnitude >= 0x40862e42fefa39f0ULL) {
        if (magnitude > 0x7ff0000000000000ULL) return __dadd_rn(x, x);
        if (magnitude == 0x7ff0000000000000ULL) return signbit(x) ? 0.0 : x;
        if (!signbit(x)) return CUDART_INF;
        if (magnitude >= 0x40874910d52d3052ULL) return 0.0;
    }
    Reduction r = reduction(x);
    double dx = __dadd_rn(__dsub_rn(x, __dmul_rn(L2H(), r.t)), __dmul_rn(L2L(), r.t));
    double dx2 = __dmul_rn(dx, dx);
    double p = __dadd_rn(__dadd_rn(1.0, __dmul_rn(dx, 0.5)),
        __dmul_rn(dx2, __dadd_rn(bits(0x3fc55555557e54ffULL),
                                __dmul_rn(dx, bits(0x3fa55555553a12f4ULL)))));
    double tx = __dmul_rn(r.th, dx);
    double fl = __dadd_rn(r.tl, __dmul_rn(tx, p));
    return fast_scale(x, r.ie, r.th, fl);
}

// Each addend is in [0, 1]. At most 262144 addends require 1093 fixed-point bits.
// Eighteen limbs preserve the exact integer in units of 2^-1074, including carries.
// Limbs below bottom are zero. Carries only increase limb indices.
struct ExactSum {
    U64 limb[18];
    int top, bottom;
    __device__ void clear() {
        for (int i = 0; i < 18; ++i) limb[i] = 0;
        top = 0;
        bottom = 18;
    }
    __device__ void add_limb(int i, U64 v) {
        if (v) bottom = min(bottom, i);
        while (v) {
            U64 sum = limb[i] + v;
            v = sum < limb[i];
            limb[i] = sum;
            top = max(top, i++);
        }
    }
    __device__ void add(double v) {
        U64 b = raw(v);
        int e = (b >> 52) & 0x7ff;
        U64 sig = (b & FRACTION) | (static_cast<U64>(e != 0) << 52);
        int shift = max(e - 1, 0), offset = shift % 64;
        add_limb(shift / 64, sig << offset);
        if (offset) add_limb(shift / 64 + 1, sig >> (64 - offset));
    }
    __device__ void merge(const ExactSum &other) {
        for (int i = other.bottom; i <= other.top; ++i) add_limb(i, other.limb[i]);
    }
    __device__ double round() const {
        int high = top * 64 + 64 - __clzll(limb[top]);
        if (high <= 52) return bits(limb[0]);
        int shift = high - 53, index = shift / 64, offset = shift % 64;
        U64 sig = limb[index] >> offset;
        if (offset && index != top) sig |= limb[index + 1] << (64 - offset);
        if (shift) {
            int r = (shift - 1) / 64;
            U64 mask = 1ULL << ((shift - 1) % 64);
            bool sticky = (limb[r] & (mask - 1)) != 0;
            for (int i = bottom; i < r; ++i) sticky |= limb[i] != 0;
            if ((limb[r] & mask) && (sticky || (sig & 1))) ++sig;
        }
        return bits((static_cast<U64>(high - 53) << 52) + sig);
    }
};

// A bin sums base-2^32 digits from at most 262144 weights and stays below 2^50.
__device__ void bin_add(U64 *bins, double value) {
    U64 b = raw(value);
    int e = (b >> 52) & 0x7ff, shift = max(e - 1, 0);
    U64 sig = (b & FRACTION) | (static_cast<U64>(e != 0) << 52);
    int i = shift / 32, offset = shift % 32;
    U64 lo = sig << offset;
    atomicAdd(bins + i, lo & 0xffffffffULL);
    atomicAdd(bins + i + 1, lo >> 32);
    if (offset) atomicAdd(bins + i + 2, sig >> (64 - offset));
}
__device__ ExactSum bin_sum(const U64 *bins) {
    ExactSum sum;
    sum.clear();
    for (int i = 0; i < 34; ++i) {
        sum.add_limb(i / 2, bins[i] << (32 * (i % 2)));
        if (i % 2) sum.add_limb(i / 2 + 1, bins[i] >> 32);
    }
    return sum;
}

__device__ double bin_round(const U64 *bins) {
    return bin_sum(bins).round();
}

// Weights in [2^-62, 1] occupy digits 30 through 33. Sixteen weights per thread
// keep each register below 2^36. Smaller weights spill exactly into warp-private bins.
struct WeightWindow {
    U64 a = 0, b = 0, c = 0, d = 0;
    __device__ void add(double w, U64 *spill) {
        U64 v = raw(w);
        int e = (v >> 52) & 0x7ff;
        if (e < 961) {
            if (w != 0.0) bin_add(spill, w);
            return;
        }
        U64 sig = (v & FRACTION) | (1ULL << 52);
        int offset = (e - 1) % 32;
        U64 lo = sig << offset;
        U64 hi = offset ? sig >> (64 - offset) : 0;
        if (e < 993) {
            a += lo & 0xffffffffULL; b += lo >> 32; c += hi;
        } else {
            b += lo & 0xffffffffULL; c += lo >> 32; d += hi;
        }
    }
    __device__ void flush(U64 *bins) {
        for (int offset = 16; offset; offset >>= 1) {
            a += __shfl_down_sync(0xffffffff, a, offset);
            b += __shfl_down_sync(0xffffffff, b, offset);
            c += __shfl_down_sync(0xffffffff, c, offset);
            d += __shfl_down_sync(0xffffffff, d, offset);
        }
        __syncwarp();
        if (threadIdx.x % 32 == 0) {
            bins[30] += a; bins[31] += b; bins[32] += c; bins[33] += d;
        }
    }
};

__device__ uint32_t key(float value) {
    uint32_t b = __float_as_uint(value);
    return b >> 31 ? b : ~(b | 0x80000000u);
}
__device__ uint32_t power_two(uint32_t n) {
    uint32_t result = 1;
    while (result < n) result <<= 1;
    return result;
}
struct Stage { double kind, value; };
struct Policy { double temperature, uniform; size_t offset, stages; };
struct Configuration {
    Policy rows[8];
    Stage stages[32];
    const Policy *external_rows;
    const Stage *external_stages;
    __device__ Policy policy(size_t row) const {
        return external_rows ? external_rows[row] : rows[row];
    }
    __device__ Stage stage(size_t index) const {
        return external_stages ? external_stages[index] : stages[index];
    }
};
static_assert(sizeof(Configuration) == 784);
constexpr size_t kTile = 4096;
struct RowData {
    uint32_t histogram[4096];
    uint32_t maximum, finite, boundary, count, collected, padding;
    U64 bins[34];
};
static_assert(sizeof(RowData) == 2085 * sizeof(double));

__global__ void initialize(RowData *data) {
    RowData &row = data[blockIdx.x];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) row.histogram[i] = 0;
    for (int i = threadIdx.x; i < 34; i += blockDim.x) row.bins[i] = 0;
    if (threadIdx.x == 0) { row.maximum = UINT32_MAX; row.finite = 0; row.collected = 0; }
}

__global__ void scan(const float *logits, size_t width, size_t tiles, RowData *data) {
    size_t row = blockIdx.x / tiles, tile = blockIdx.x % tiles;
    logits += row * width;
    __shared__ uint32_t histogram[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) histogram[i] = 0;
    __syncthreads();
    uint32_t maximum = UINT32_MAX, finite = 0;
    size_t end = min(width, (tile + 1) * kTile);
    for (size_t i = tile * kTile + threadIdx.x; i < end; i += blockDim.x) {
        if (isfinite(logits[i])) {
            uint32_t k = key(logits[i]);
            maximum = min(maximum, k);
            ++finite;
            atomicAdd(histogram + (k >> 20), 1u);
        }
    }
    for (int offset = 16; offset; offset >>= 1) {
        maximum = min(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
        finite += __shfl_down_sync(0xffffffff, finite, offset);
    }
    if (threadIdx.x % 32 == 0) {
        atomicMin(&data[row].maximum, maximum);
        atomicAdd(&data[row].finite, finite);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 4096; i += blockDim.x)
        if (histogram[i]) atomicAdd(data[row].histogram + i, histogram[i]);
}

__device__ uint32_t head_boundary(const uint32_t *histogram, uint32_t target, uint32_t &count) {
    count = 0;
    for (uint32_t i = 0; i < 4096; ++i) {
        count += histogram[i];
        if (count >= target) return i;
    }
    return 4095;
}

__global__ void prepare_heads(RowData *data, Configuration config) {
    RowData &row = data[blockIdx.x];
    __shared__ uint32_t histogram[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) histogram[i] = row.histogram[i];
    __syncthreads();
    if (threadIdx.x != 0) return;
    Policy policy = config.policy(blockIdx.x);
    uint32_t target = min(1024u, row.finite);
    if (!policy.stages) target = row.finite;
    else if (config.stage(policy.offset).kind == 0)
        target = min(row.finite, static_cast<uint32_t>(config.stage(policy.offset).value));
    row.boundary = head_boundary(histogram, target, row.count);
}

__device__ double scaled_maximum(uint32_t maximum, double temperature) {
    uint32_t b = maximum >> 31 ? maximum : ~maximum & 0x7fffffffu;
    return __ddiv_rn(static_cast<double>(__uint_as_float(b)), temperature);
}

__global__ void cache_weights(const float *logits, size_t width, size_t tiles, size_t stride,
                              Configuration config, RowData *data, double *weights, U64 *keys) {
    size_t row = blockIdx.x / tiles, tile = blockIdx.x % tiles;
    double temperature = config.policy(row).temperature;
    double highest = scaled_maximum(data[row].maximum, temperature);
    if (!data[row].finite || !isfinite(highest)) return;
    logits += row * width;
    weights += row * width * 2;
    keys += row * stride * 2;
    __shared__ U64 bins[8][34];
    for (int i = threadIdx.x; i < 8 * 34; i += blockDim.x) bins[i / 34][i % 34] = 0;
    __syncthreads();
    WeightWindow window;
    size_t end = min(width, (tile + 1) * kTile);
    for (size_t i = tile * kTile + threadIdx.x; i < end; i += blockDim.x) {
        double w = 0.0;
        if (isfinite(logits[i])) {
            w = cr_exp(__dsub_rn(__ddiv_rn(static_cast<double>(logits[i]), temperature), highest));
            uint32_t k = key(logits[i]);
            if ((k >> 20) <= data[row].boundary) {
                uint32_t slot = atomicAdd(&data[row].collected, 1u);
                keys[slot] = (static_cast<U64>(k) << 32) | i;
            }
        }
        weights[i] = w;
        window.add(w, bins[threadIdx.x / 32]);
    }
    window.flush(bins[threadIdx.x / 32]);
    __syncthreads();
    if (threadIdx.x < 34) {
        U64 value = 0;
        for (int warp = 0; warp < 8; ++warp) value += bins[warp][threadIdx.x];
        if (value) atomicAdd(data[row].bins + threadIdx.x, value);
    }
}

using SmallSort = cub::BlockRadixSort<U64, 256, 1>;
using HeadSort = cub::BlockRadixSort<U64, 256, 8>;
struct SampleShared {
    U64 keys[2048];
    union {
        SmallSort::TempStorage small_sort;
        HeadSort::TempStorage head_sort;
        ExactSum chunks[64];
        U64 mass_bins[64][34];
    } work;
    uint32_t nonzero[64];
    uint32_t count, boundary, target, kept, winner, last, result;
    uint32_t minimum, shift;
    double total;
};
static_assert(sizeof(SampleShared) <= 48 * 1024);

__device__ void global_sort(U64 *keys, uint32_t n) {
    uint32_t padded = power_two(n);
    for (uint32_t i = n + threadIdx.x; i < padded; i += blockDim.x) keys[i] = UINT64_MAX;
    __syncthreads();
    for (uint32_t size = 2; size <= padded; size <<= 1) {
        for (uint32_t stride = size >> 1; stride; stride >>= 1) {
            for (uint32_t i = threadIdx.x; i < padded; i += blockDim.x) {
                uint32_t j = i ^ stride;
                if (j > i) {
                    U64 a = keys[i], b = keys[j];
                    if ((a > b) == ((i & size) == 0)) { keys[i] = b; keys[j] = a; }
                }
            }
            __syncthreads();
        }
    }
}

__device__ U64 *sort_candidates(SampleShared &s, U64 *keys, uint32_t n, bool token_order) {
    if (n == 1) return keys;
    // Token ids use at most 18 bits. The extra bit keeps padding after every token.
    int end_bit = token_order ? 19 : 64;
    if (n <= 256) {
        U64 item[1] = {threadIdx.x < n ? keys[threadIdx.x] : UINT64_MAX};
        SmallSort(s.work.small_sort).Sort(item, 0, end_bit);
        __syncthreads();
        s.keys[threadIdx.x] = item[0];
    } else if (n <= 2048) {
        U64 item[8];
        for (int i = 0; i < 8; ++i) {
            uint32_t index = threadIdx.x * 8 + i;
            item[i] = index < n ? keys[index] : UINT64_MAX;
        }
        HeadSort(s.work.head_sort).Sort(item, 0, end_bit);
        __syncthreads();
        for (int i = 0; i < 8; ++i) s.keys[threadIdx.x * 8 + i] = item[i];
    } else {
        global_sort(keys, n);
        return keys;
    }
    __syncthreads();
    return s.keys;
}

__device__ void scan_up(SampleShared &s) {
    for (uint32_t stride = 1; stride < 64; stride <<= 1) {
        uint32_t i = (threadIdx.x + 1) * stride * 2 - 1;
        if (i < 64) s.work.chunks[i].merge(s.work.chunks[i - stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) s.total = s.work.chunks[63].round();
    __syncthreads();
}

__device__ void scan_down(SampleShared &s) {
    if (threadIdx.x == 0) s.work.chunks[63].clear();
    __syncthreads();
    for (uint32_t stride = 32; stride; stride >>= 1) {
        uint32_t i = (threadIdx.x + 1) * stride * 2 - 1;
        if (i < 64) {
            ExactSum left = s.work.chunks[i - stride];
            s.work.chunks[i - stride] = s.work.chunks[i];
            s.work.chunks[i].merge(left);
        }
        __syncthreads();
    }
}

__device__ void chunk_sums(SampleShared &s, const U64 *keys, const double *p, uint32_t n) {
    if (threadIdx.x == 0) s.last = 0;
    __syncthreads();
    if (threadIdx.x < 64) {
        uint32_t size = (n + 63) / 64, last = 0;
        uint32_t start = threadIdx.x * size, end = min(n, start + size);
        ExactSum sum;
        sum.clear();
        for (uint32_t i = start; i < end; ++i) {
            double value = p[static_cast<uint32_t>(keys[i])];
            sum.add(value);
            if (value > 0.0) last = i + 1;
        }
        s.work.chunks[threadIdx.x] = sum;
        s.nonzero[threadIdx.x] = last != 0;
        if (last) atomicMax(&s.last, last);
    }
    __syncthreads();
    scan_up(s);
}

__device__ double kept_total(SampleShared &s, const U64 *keys, const double *p, uint32_t n) {
    if (n == 1) return p[static_cast<uint32_t>(keys[0])];
    chunk_sums(s, keys, p, n);
    return s.total;
}

__device__ bool reaches(double prefix, double mass, bool selection) {
    return selection ? mass < prefix : prefix >= mass;
}

__device__ uint32_t scan_prefix(const U64 *keys, const double *p, uint32_t start,
                                uint32_t end, double mass, bool selection, ExactSum &sum,
                                uint32_t &last) {
    uint32_t result = UINT32_MAX;
    for (uint32_t i = start; i < end; ++i) {
        double value = p[static_cast<uint32_t>(keys[i])];
        sum.add(value);
        if (value > 0.0) {
            last = i + 1;
            if (result == UINT32_MAX && reaches(sum.round(), mass, selection)) result = i;
        }
    }
    return result;
}

__device__ uint32_t short_prefix(SampleShared &s, const U64 *keys, const double *p,
                                 uint32_t n, double mass, bool selection) {
    if (threadIdx.x == 0) {
        ExactSum sum;
        sum.clear();
        s.last = 0;
        s.result = scan_prefix(keys, p, 0, n, mass, selection, sum, s.last);
    }
    __syncthreads();
    return s.result;
}

__device__ void winning_chunk(SampleShared &s, double mass, bool selection) {
    if (threadIdx.x == 0) { s.winner = UINT32_MAX; s.result = UINT32_MAX; }
    __syncthreads();
    if (threadIdx.x < 64 && s.nonzero[threadIdx.x]) {
        double inclusive = threadIdx.x == 63 ? s.total : s.work.chunks[threadIdx.x + 1].round();
        if (reaches(inclusive, mass, selection)) atomicMin(&s.winner, threadIdx.x);
    }
    __syncthreads();
}

// The exclusive scan merges fixed-point integers. Only the winning chunk rounds each
// local prefix. Monotone rounding makes its first crossing the row's first crossing.
__device__ uint32_t find_prefix(SampleShared &s, const U64 *keys, const double *p,
                                uint32_t n, double mass, bool selection) {
    if (n <= 32) return short_prefix(s, keys, p, n, mass, selection);
    chunk_sums(s, keys, p, n);
    scan_down(s);
    winning_chunk(s, mass, selection);
    if (threadIdx.x == s.winner) {
        uint32_t size = (n + 63) / 64, last = 0;
        uint32_t start = threadIdx.x * size, end = min(n, start + size);
        ExactSum sum = s.work.chunks[threadIdx.x];
        s.result = scan_prefix(keys, p, start, end, mass, selection, sum, last);
    }
    __syncthreads();
    return s.result;
}

__device__ uint32_t mass_bin(const SampleShared &s, U64 k) {
    return (static_cast<uint32_t>(k >> 32) - s.minimum) >> s.shift;
}

__device__ void initialize_mass_bins(SampleShared &s, const U64 *keys, uint32_t n) {
    if (threadIdx.x == 0) { s.minimum = UINT32_MAX; s.boundary = 0; }
    for (uint32_t i = threadIdx.x; i < 64 * 34; i += blockDim.x)
        s.work.mass_bins[i / 34][i % 34] = 0;
    if (threadIdx.x < 64) s.nonzero[threadIdx.x] = 0;
    __syncthreads();
    uint32_t low = UINT32_MAX, high = 0;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        uint32_t k = keys[i] >> 32;
        low = min(low, k); high = max(high, k);
    }
    atomicMin(&s.minimum, low);
    atomicMax(&s.boundary, high);
    __syncthreads();
    if (threadIdx.x == 0) s.shift = max(0, 32 - __clz(s.boundary - s.minimum) - 6);
    __syncthreads();
}

__device__ void candidate_mass_bins(SampleShared &s, const U64 *keys, const double *p,
                                    uint32_t n) {
    initialize_mass_bins(s, keys, n);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        uint32_t bin = mass_bin(s, keys[i]);
        double value = p[static_cast<uint32_t>(keys[i])];
        if (value > 0.0) {
            bin_add(s.work.mass_bins[bin], value);
            atomicAdd(s.nonzero + bin, 1u);
        }
    }
    __syncthreads();
    ExactSum sum;
    if (threadIdx.x < 64) sum = bin_sum(s.work.mass_bins[threadIdx.x]);
    __syncthreads();
    if (threadIdx.x < 64) s.work.chunks[threadIdx.x] = sum;
    __syncthreads();
    scan_up(s);
    scan_down(s);
}

// Exact bin masses contain rounded w/S values. Ordered bin prefixes have the same
// exact sum as sorted token prefixes at bin boundaries. The cut bin retains all ties.
__device__ uint32_t mass_head(SampleShared &s, const U64 *keys, U64 *head,
                              const double *p, uint32_t n, double mass) {
    candidate_mass_bins(s, keys, p, n);
    winning_chunk(s, mass, false);
    if (s.winner == UINT32_MAX) return 0;
    if (threadIdx.x == 0) s.result = 0;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        if (mass_bin(s, keys[i]) <= s.winner) {
            uint32_t slot = atomicAdd(&s.result, 1u);
            head[slot] = keys[i];
        }
    }
    __syncthreads();
    return s.result;
}

__device__ uint32_t min_p_cut(SampleShared &s, double fraction, const U64 *keys,
                               const double *p, uint32_t n) {
    double floor = __dmul_rn(fraction, p[static_cast<uint32_t>(keys[0])]);
    if (threadIdx.x == 0) s.result = n;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
        if (p[static_cast<uint32_t>(keys[i])] < floor) atomicMin(&s.result, i);
    __syncthreads();
    return s.result;
}

__device__ uint32_t cut(SampleShared &s, Stage stage, const U64 *keys, const double *p,
                         uint32_t n, bool full) {
    if (stage.kind == 0) {
        if (!full && stage.value > n) return UINT32_MAX;
        return min(static_cast<uint32_t>(stage.value), n);
    }
    if (stage.kind == 1) {
        uint32_t index = find_prefix(s, keys, p, n, stage.value, false);
        if (index != UINT32_MAX) return index + 1;
    } else {
        uint32_t keep = min_p_cut(s, stage.value, keys, p, n);
        if (keep < n) return keep;
    }
    return full ? n : UINT32_MAX;
}

__device__ void collect(SampleShared &s, const RowData &data, const float *logits,
                         uint32_t width, U64 *keys) {
    if (threadIdx.x == 0) {
        s.boundary = head_boundary(data.histogram, s.target, s.count);
        s.count = 0;
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        if (isfinite(logits[i]) && (key(logits[i]) >> 20) <= s.boundary) {
            uint32_t slot = atomicAdd(&s.count, 1u);
            keys[slot] = (static_cast<U64>(key(logits[i])) << 32) | i;
        }
    }
    __syncthreads();
}

__device__ bool valid_row(SampleShared &s, const RowData &data, Policy policy,
                          uint32_t *output) {
    if (threadIdx.x == 0) {
        s.total = bin_round(data.bins);
        s.count = data.count;
        s.target = min(1024u, data.finite);
        double highest = scaled_maximum(data.maximum, policy.temperature);
        if (!data.finite || !isfinite(highest) || !(s.total > 0.0) || !isfinite(s.total)) output[1] = 1;
    }
    __syncthreads();
    return output[1] != 1;
}

__device__ void normalize_candidates(const U64 *keys, const double *weights, double *p,
                                     uint32_t n, double total) {
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        uint32_t token = keys[i];
        p[token] = __ddiv_rn(weights[token], total);
    }
    __syncthreads();
}

__device__ U64 *narrow_head(SampleShared &s, Stage stage, U64 *keys, U64 *head,
                           const double *p, bool full) {
    if (stage.kind != 1) return keys;
    uint32_t count = mass_head(s, keys, head, p, s.count, stage.value);
    if (count == 0) return full ? keys : nullptr;
    if (threadIdx.x == 0) s.count = count;
    __syncthreads();
    return head;
}

__device__ U64 *first_stage(SampleShared &s, const RowData &data, const float *logits,
                            uint32_t width, size_t stride, Policy policy, Configuration config,
                            U64 *global_keys, const double *weights, double *p) {
    double total = s.total;
    Stage stage = policy.stages ? config.stage(policy.offset) : Stage{0, static_cast<double>(data.finite)};
    while (true) {
        normalize_candidates(global_keys, weights, p, s.count, total);
        bool full = s.count == data.finite;
        U64 *keys = narrow_head(s, stage, global_keys, global_keys + stride, p, full);
        uint32_t keep = UINT32_MAX;
        if (keys) {
            keys = sort_candidates(s, keys, s.count, false);
            keep = cut(s, stage, keys, p, s.count, full);
        }
        if (threadIdx.x == 0) { s.kept = keep; s.target = min(data.finite, s.target * 2); }
        __syncthreads();
        if (s.kept != UINT32_MAX) return keys;
        collect(s, data, logits, width, global_keys);
    }
}

__device__ bool renormalize(SampleShared &s, const U64 *keys, double *p, uint32_t keep) {
    // Callers still read s.kept and s.count while computing keep.
    __syncthreads();
    if (threadIdx.x == 0) s.kept = max(1u, keep);
    __syncthreads();
    double normalizer = kept_total(s, keys, p, s.kept);
    // The singleton path reads p in every warp before any probability is replaced.
    __syncthreads();
    if (!(normalizer > 0.0) || !isfinite(normalizer)) return false;
    for (uint32_t i = threadIdx.x; i < s.kept; i += blockDim.x) {
        uint32_t token = keys[i];
        p[token] = __ddiv_rn(p[token], normalizer);
    }
    if (threadIdx.x == 0) s.count = s.kept;
    __syncthreads();
    return true;
}

__device__ bool apply_stages(SampleShared &s, const U64 *keys, double *p,
                             Policy policy, Configuration config) {
    for (size_t stage = 0; stage < policy.stages; ++stage) {
        uint32_t keep = stage ? cut(s, config.stage(policy.offset + stage), keys, p, s.count, true) : s.kept;
        if (!renormalize(s, keys, p, keep)) return false;
    }
    return true;
}

__device__ void debug_probabilities(double *debug, size_t width, const U64 *keys,
                                    const double *p, uint32_t kept) {
    if (!debug) return;
    for (size_t i = threadIdx.x; i < width; i += blockDim.x) debug[i] = 0.0;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < kept; i += blockDim.x) {
        uint32_t token = keys[i];
        debug[token] = p[token];
    }
}

__device__ void select_token(SampleShared &s, U64 *keys, const double *p,
                             double uniform, uint32_t *output) {
    for (uint32_t i = threadIdx.x; i < s.kept; i += blockDim.x) keys[i] = static_cast<uint32_t>(keys[i]);
    __syncthreads();
    keys = sort_candidates(s, keys, s.kept, true);
    uint32_t selected = find_prefix(s, keys, p, s.kept, uniform, true);
    if (threadIdx.x == 0) {
        uint32_t index = selected == UINT32_MAX ? s.last - 1 : selected;
        output[0] = keys[index];
        output[1] = 0;
    }
}

__global__ void sample(const float *logits, size_t width, size_t stride,
                       Configuration config, uint32_t *output, double *all_weights,
                       U64 *all_keys, const RowData *data, double *debug) {
    const size_t row = blockIdx.x;
    output += 2 * row;
    if (threadIdx.x == 0) { output[0] = 0; output[1] = 2; }
    if (width > 262144) return;
    __shared__ SampleShared s;
    Policy policy = config.policy(row);
    if (!valid_row(s, data[row], policy, output)) return;
    double *weights = all_weights + row * width * 2, *p = weights + width;
    U64 *keys = first_stage(s, data[row], logits + row * width, width, stride, policy,
                            config, all_keys + row * stride * 2, weights, p);
    if (!apply_stages(s, keys, p, policy, config)) {
        if (threadIdx.x == 0) output[1] = 1;
        return;
    }
    debug_probabilities(debug ? debug + row * width : nullptr, width, keys, p, s.kept);
    select_token(s, keys, p, policy.uniform, output);
}
__global__ void exp_probe(const double *input, double *output, size_t count) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = cr_exp(input[i]);
}
}

extern "C" int ie_launch_sample_rows(const float *logits, size_t width, size_t rows, size_t stride,
    leone_sampler::Configuration config, uint32_t *output, double *weights, double *keys,
    double *statistics, double *debug, void *stream) {
    auto cuda_stream = static_cast<cudaStream_t>(stream);
    auto data = reinterpret_cast<leone_sampler::RowData *>(statistics);
    auto packed = reinterpret_cast<leone_sampler::U64 *>(keys);
    unsigned int row_grid = static_cast<unsigned int>(rows);
    if (width <= 262144) {
        size_t tiles = (width + leone_sampler::kTile - 1) / leone_sampler::kTile;
        unsigned int grid = static_cast<unsigned int>(tiles * rows);
        leone_sampler::initialize<<<row_grid, 256, 0, cuda_stream>>>(data);
        auto error = cudaGetLastError();
        if (error != cudaSuccess) return static_cast<int>(error);
        leone_sampler::scan<<<grid, 256, 0, cuda_stream>>>(logits, width, tiles, data);
        error = cudaGetLastError();
        if (error != cudaSuccess) return static_cast<int>(error);
        leone_sampler::prepare_heads<<<row_grid, 256, 0, cuda_stream>>>(data, config);
        error = cudaGetLastError();
        if (error != cudaSuccess) return static_cast<int>(error);
        leone_sampler::cache_weights<<<grid, 256, 0, cuda_stream>>>(logits, width, tiles, stride, config, data, weights, packed);
        error = cudaGetLastError();
        if (error != cudaSuccess) return static_cast<int>(error);
    }
    leone_sampler::sample<<<row_grid, 256, 0, cuda_stream>>>(logits, width, stride, config, output,
        weights, packed, data, debug);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int ie_sampler_exp(const double *input, double *output, size_t count, void *stream) {
    leone_sampler::exp_probe<<<static_cast<unsigned int>((count + 255) / 256), 256, 0,
        static_cast<cudaStream_t>(stream)>>>(input, output, count);
    return static_cast<int>(cudaGetLastError());
}
