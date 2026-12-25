// Dequantization of weight type T (the ggml type id, specialization constant 1) with SBB bytes per 256-element
// super-block (constant 2): ports of QI<T> and deq8<T> in kernels.cu, which port src/quant/mod.rs (from llama.cpp
// ggml-quants.c, MIT License, ggml authors).
#include "tables.glsl"
layout(constant_id = 1) const uint T = 0;
layout(constant_id = 2) const uint SBB = 1024;
// With SHARED_TABLES defined, the IQ3_S / IQ3_XXS / IQ2_S grids come from shared memory, which the shader fills
// with load_tables (all its invocations) first; the IQ4_NL LUT lives directly in register constants.
// Bytes of kvalues_iq4nl 0-7 and 8-15. A select and a shift: a constant array indexed per value ran IQ4_NL at a
// third of the speed of Q4_0.
int iq4_lut(uint nib) {
    uint64_t t = nib < 8u ? 0xF6EADDCFBFAD9881ul : 0x7159453526190D01ul;
    return int(uint(t >> (8u * (nib & 7u))) << 24) >> 24;
}
// kvalues_fp4 (E2M1 values times 2): magnitudes in two 32-bit words, sign from bit 3. No 64-bit shift.
int fp4_lut(uint nib) {
    uint m = nib & 7u, t = m < 4u ? 0x03020100u : 0x0C080604u;
    int v = int((t >> (8u * (m & 3u))) & 255u);
    return (nib & 8u) != 0u ? -v : v;
}
// An unsigned E4M3 scale halved (ue4m3 in kernels.cu); 0x7F is 0.
float ue4m3(uint x) {
    uint e = (x >> 3) & 15u, m = x & 7u;
    return x == 0x7Fu ? 0.0 : e != 0u ? uintBitsToFloat((e + 119u) << 23 | m << 20) : float(m) * (1.0 / 1024.0);
}
#ifdef SHARED_TABLES
// Sized by T (1 entry for the other types), so only the table in use takes shared memory.
shared uint s_g3[T == 21 ? 512 : (T == 18 ? 256 : 1)];
shared uint64_t s_g2[T == 22 ? 1024 : 1];
// IQ4_NL / IQ4_XS / MXFP4 / NVFP4: the values of two codes (the low nibble of the index, then the high) as the two low bytes.
shared uint s_iq4[T == 20 || T == 23 || T == 39 || T == 40 ? 256 : 1];
#define IQ3S_GRID s_g3
#define IQ3XXS_GRID s_g3
#define IQ2S_GRID s_g2
#else
#define IQ3S_GRID iq3s_grid
#define IQ3XXS_GRID iq3xxs_grid
#define IQ2S_GRID iq2s_grid
void load_tables() {}  // the tables come from the buffer
#endif


uint u8_(U8 w, uint o) { return uint(w.v[o]); }
uint ld16(U8 w, uint o) { return uint(U16(uint64_t(w)).v[o >> 1]); }  // 2-aligned only (every quant field is)
uint ld32(U8 w, uint o) { return ld16(w, o) | ld16(w, o + 2) << 16; }
float h2f(uint h) { return float(uint16BitsToFloat16(uint16_t(h))); }
float ldh(U8 w, uint o) { return h2f(ld16(w, o)); }
float f8_e4m3_to_f32(uint x) {
    uint ax = x & 0x7Fu;
    if (ax == 0u || ax == 0x7Fu) return 0.0;
    uint exp = ax >> 3u, man = ax & 7u;
    float mag = (exp == 0u) ? float(man) * (1.0 / 512.0) : uintBitsToFloat(((exp + 120u) << 23u) | (man << 20u));
    return (x & 0x80u) != 0u ? -mag : mag;
}
// Bytes of a row of `cols` values (a multiple of the type's block).
uint rowb(uint cols) { return cols * SBB / 256; }
int sb(uint x) { return int(x << 24) >> 24; }  // the low byte, signed
// 3^n, n < 5, with no table (an array indexed by a runtime n may go to local memory).
uint tq_pow3(uint n) { return n == 4u ? 81u : (0x1B090301u >> (8u * n)) & 255u; }
// TQ1_0 trit n of byte v: v * 3^n in u8, then (3 q) >> 8, minus 1 (llama.cpp dequantize_row_tq1_0).
int tq1_trit(uint v, uint n) { uint q = (v * tq_pow3(n)) & 255u; return int((q * 3u) >> 8) - 1; }
// Trit n of each byte of w (p = 3^n) as a byte 0..2, two bytes at a time in 16-bit lanes. mk picks the bytes
// (0x00ff00ff: all four); p may differ between the two 16-bit lanes.
uint trit4(uint w, uint mk, uint p) {
    uint a = ((w & mk) * p) & 0x00ff00ffu, c = (((w >> 8) & mk) * p) & 0x00ff00ffu;
    return (((a * 3u) >> 8) & 0x00030003u) | ((((c * 3u) >> 8) & 0x00030003u) << 8);
}

// IQ1_M (T 29) or IQ1_S (19) sub-block l of block ib: grid index, scale and the sign of the 1/8 offset.
void iq1_sub(U8 w, uint b, uint ib, uint l, out uint idx, out float dl, out bool neg) {
    if (T == 29) {  // d is split over the top nibbles of the four scale words
        uint s0 = ld16(w, b + 48), s1 = ld16(w, b + 50), s2 = ld16(w, b + 52), s3 = ld16(w, b + 54);
        float d = h2f((s0 >> 12) | ((s1 >> 8) & 0xF0) | ((s2 >> 4) & 0xF00) | (s3 & 0xF000));
        uint sc = ld16(w, b + 48 + 2 * (ib / 2)), qh = u8_(w, b + 32 + 2 * ib + l / 2) >> (4 * (l & 1));
        dl = d * float(2 * ((sc >> (6 * (ib & 1) + 3 * (l >> 1))) & 7) + 1);
        idx = u8_(w, b + 4 * ib + l) | (qh & 7) << 8;
        neg = (qh & 8) != 0;
    } else {
        uint qh = ld16(w, b + 34 + 2 * ib);
        dl = ldh(w, b) * float(2 * ((qh >> 12) & 7) + 1);
        idx = u8_(w, b + 2 + 4 * ib + l) | ((qh >> (3 * l)) & 7) << 8;
        neg = (qh & 0x8000) != 0;
    }
}

// Sign j of the 8 sign bits sg applied to grid byte j of g.
int sgn(uint g, uint sg, uint j) { int v = int((g >> (8 * (j & 3))) & 255); return ((sg >> j) & 1) != 0 ? -v : v; }

layout(buffer_reference, std430, buffer_reference_align = 8) buffer U32x2 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer U32x4 { uvec4 v[]; };
// Q4_K, Q5_K and IQ4_XS blocks (144, 176, 136 bytes) and every field ld8 reads in them are 8-aligned; Q2_K's (84) and NVFP4's (36) 4-aligned.
const bool A8 = T == 12 || T == 13 || T == 23;
const bool A4 = T == 10 || T == 3 || T == 7 || T == 40 || T == 43;  // and Q4_1, Q5_1, NVFP4, F8_E4M3 (20, 24, 36, 4n)
// 8 bytes at 2-aligned w + o: one load for the A8 types, two word loads for A4, else the three words around them
// shifted (ld8a2 in kernels.cu) without a branch: in Q8_0 the lanes of a subgroup differ in alignment.
uvec2 ld8(U8 w, uint o) {
    uint64_t a = uint64_t(w) + o;
    if (A8) return U32x2(a).v[0];
    if (A4) { U32 u = U32(a); return uvec2(u.v[0], u.v[1]); }
    uint sh = uint(a & 2) * 8, w0 = U32(a & ~3ul).v[0], w1 = U32((a & ~3ul) + 4).v[0], w2 = U32((a + 7) & ~3ul).v[0];
    return uvec2(uint(packUint2x32(uvec2(w0, w1)) >> sh), uint(packUint2x32(uvec2(w1, w2)) >> sh));
}
// 8 bytes at any byte alignment a .. a + 7 as two words. The tail word is read with 16- and 8-bit loads so no byte
// past a + 7 is touched (an MXFP4 block starts at an odd address).
uvec2 ld8a(uint64_t a) {
    uint64_t base4 = a & ~3ul;
    U32 p = U32(base4);
    uint w0 = p.v[0], w1 = p.v[1], r = uint(a & 3ul);
    if (r == 0u) return uvec2(w0, w1);
    uint tail;
    if (r == 1u) tail = uint(U8(base4 + 8ul).v[0]);
    else if (r == 2u) tail = uint(U16(base4 + 8ul).v[0]);
    else tail = uint(U16(base4 + 8ul).v[0]) | (uint(U8(base4 + 10ul).v[0]) << 16);
    uint sh = r * 8u;
    return uvec2((w0 >> sh) | (w1 << (32u - sh)), (w1 >> sh) | (tail << (32u - sh)));
}

// MXFP4 (T 39): 8 code values in the words at o, sh 0 for the low nibbles and 4 for the high ones, packed into
// two int8 words. With SHARED_TABLES two codes are one table lookup.
void mxfp4_nibbles(uvec2 v, uint sh, out uint lo, out uint hi) {
    uint a = (v.x >> sh) & 0x0F0F0F0Fu, c = (v.y >> sh) & 0x0F0F0F0Fu;
#ifdef SHARED_TABLES
    lo = s_iq4[(a & 15u) | ((a >> 4) & 0xF0u)] | s_iq4[((a >> 16) & 15u) | ((a >> 20) & 0xF0u)] << 16u;
    hi = s_iq4[(c & 15u) | ((c >> 4) & 0xF0u)] | s_iq4[((c >> 16) & 15u) | ((c >> 20) & 0xF0u)] << 16u;
#else
    lo = pack4(fp4_lut(a & 15u), fp4_lut((a >> 8) & 15u), fp4_lut((a >> 16) & 15u), fp4_lut((a >> 24) & 15u));
    hi = pack4(fp4_lut(c & 15u), fp4_lut((c >> 8) & 15u), fp4_lut((c >> 16) & 15u), fp4_lut((c >> 24) & 15u));
#endif
}

void mxfp4_codes(U8 w, uint o, uint sh, out uint lo, out uint hi) {
    mxfp4_nibbles(ld8a(uint64_t(w) + o), sh, lo, hi);
}

void mxfp4_decode(U8 w, uint b, uint sub, out uint lo, out uint hi, out float d) {
    uint l = sub & 3u, p = b + 17u * (sub >> 2u), e = u8_(w, p);
    // The scale is halved for the doubled E2M1 values (unpack_mxfp4): 2^(e - 128), e 0 and 1 subnormal.
    d = uintBitsToFloat(e < 2u ? 0x00200000u << e : (e - 1u) << 23u);
    mxfp4_codes(w, p + 1u + (l & 1u) * 8u, (l >> 1) * 4u, lo, hi);
}

// IQ4_NL / IQ4_XS: 8 code values in the words at o, sh 0 for the low nibbles and 4 for the high ones, packed into
// two int8 words. With SHARED_TABLES two codes are one table lookup.
void iq4_nibbles(uvec2 v, uint sh, out uint lo, out uint hi) {
    uint a = (v.x >> sh) & 0x0F0F0F0Fu, c = (v.y >> sh) & 0x0F0F0F0Fu;
#ifdef SHARED_TABLES
    lo = s_iq4[(a & 15u) | ((a >> 4) & 0xF0u)] | s_iq4[((a >> 16) & 15u) | ((a >> 20) & 0xF0u)] << 16u;
    hi = s_iq4[(c & 15u) | ((c >> 4) & 0xF0u)] | s_iq4[((c >> 16) & 15u) | ((c >> 20) & 0xF0u)] << 16u;
#else
    lo = pack4(iq4_lut(a & 15u), iq4_lut((a >> 8) & 15u), iq4_lut((a >> 16) & 15u), iq4_lut((a >> 24) & 15u));
    hi = pack4(iq4_lut(c & 15u), iq4_lut((c >> 8) & 15u), iq4_lut((c >> 16) & 15u), iq4_lut((c >> 24) & 15u));
#endif
}

#ifdef SHARED_TABLES
void load_tables() {
    uint li = gl_LocalInvocationIndex, n = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    if (T == 18) { for (uint i = li; i < 256; i += n) s_g3[i] = iq3xxs_grid[i]; barrier(); }
    if (T == 21) { for (uint i = li; i < 512; i += n) s_g3[i] = iq3s_grid[i]; barrier(); }
    if (T == 22) { for (uint i = li; i < 1024; i += n) s_g2[i] = iq2s_grid[i]; barrier(); }
    if (T == 20 || T == 23) { for (uint i = li; i < 256; i += n) s_iq4[i] = uint(iq4_lut(i & 15) & 255) | uint(iq4_lut(i >> 4) & 255) << 8; barrier(); }
    if (T == 39 || T == 40) { for (uint i = li; i < 256; i += n) s_iq4[i] = uint(fp4_lut(i & 15) & 255) | uint(fp4_lut(i >> 4) & 255) << 8; barrier(); }
}
#endif
// Bytewise a - c (each byte of a below 128; CUDA __vsub4).
uint vsub4(uint a, uint c) { return ((a | 0x80808080u) - c) ^ 0x80808080u; }
// Four 2-bit codes in the low byte of x to four bytes (CUDA mi50-lab IQ/Q2 sign/code expansion): two shifts and masks.
uint spread2(uint x) {
    uint t = (x | (x << 12)) & 0x000F000Fu;
    return (t | (t << 6)) & 0x03030303u;
}
// The types QI<T> in kernels.cu reads with word loads: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K.
const bool WORDS = T == 2 || T == 3 || T == 6 || T == 7 || T == 8 || (T >= 10 && T <= 14);
// Types with a min (QI<T>::MIN): value d q - m.
const bool MIN = T == 3 || T == 7 || T == 10 || T == 12 || T == 13;

// qi8 for the WORDS types, the 8 int8 values packed in lo, hi (QI<T>::get).
void qw_k(U8 w, uint b, uint sub, out uint lo, out uint hi, out float d, out float m) {
    m = 0.0;
    uvec2 v;
    if (T == 8) {  // Q8_0, 8 blocks of 34
        uint p = b + 34 * (sub >> 2);
        d = ldh(w, p);
        v = ld8(w, p + 2 + (sub & 3) * 8); lo = v.x; hi = v.y;
    } else if (T == 10) {  // Q2_K
        uint e = sub * 8, n = e >> 7, r = e & 127, j = r >> 5, r2 = r & 31;
        uint s = u8_(w, b + n * 8 + j * 2 + (r2 >> 4));
        d = ldh(w, b + 80) * float(s & 15); m = ldh(w, b + 82) * float(s >> 4);
        v = ld8(w, b + 16 + 32 * n + r2);
        lo = (v.x >> (2 * j)) & 0x03030303u; hi = (v.y >> (2 * j)) & 0x03030303u;
    } else if (T == 11) {  // Q3_K: value = 2 low bits + 4 * high bit - 4
        uint e = sub * 8, n = e >> 7, r = e & 127, j = r >> 5, i0 = r & 31, is = n * 8 + j * 2 + (i0 >> 4), sc = b + 96;
        uint low = (u8_(w, sc + (is & 7)) >> ((is & 8) >> 1)) & 15;
        uint hs = (u8_(w, sc + 8 + (is & 3)) >> (2 * (is >> 2))) & 3, hb = 4 * n + j;
        d = ldh(w, b + 108) * float(int(low | hs << 4) - 32);
        uvec2 h = ld8(w, b + i0);
        v = ld8(w, b + 32 + 32 * n + i0);
        lo = vsub4(((v.x >> (2 * j)) & 0x03030303u) | ((h.x >> hb) & 0x01010101u) << 2, 0x04040404u);
        hi = vsub4(((v.y >> (2 * j)) & 0x03030303u) | ((h.y >> hb) & 0x01010101u) << 2, 0x04040404u);
    } else if (T == 12 || T == 13) {  // Q4_K, Q5_K
        uint e = sub * 8, j = e >> 6, h = (e >> 5) & 1, r = e & 31, s, mi, bit = 2 * j + h, dm;
        // k4_dm<true>: d, dmin and the 12 scale bytes from word loads (both blocks are 4-aligned, 144 and 176 bytes)
        U32 u = U32(uint64_t(w) + b);
        uint sh = 8 * (bit & 3), sa = (u.v[1] >> sh) & 255, sc = (u.v[2] >> sh) & 255, se = (u.v[3] >> sh) & 255;
        dm = u.v[0];
        if (bit < 4) { s = sa & 63; mi = sc & 63; }
        else { s = (se & 15) | (sa >> 6) << 4; mi = (se >> 4) | (sc >> 6) << 4; }
        d = h2f(dm & 0xFFFF) * float(s); m = h2f(dm >> 16) * float(mi);
        v = ld8(w, b + (T == 12 ? 16 : 48) + 32 * j + r);
        lo = (v.x >> (4 * h)) & 0x0F0F0F0Fu; hi = (v.y >> (4 * h)) & 0x0F0F0F0Fu;
        if (T == 13) {
            uvec2 qh = ld8(w, b + 16 + r);
            lo |= ((qh.x >> bit) & 0x01010101u) << 4; hi |= ((qh.y >> bit) & 0x01010101u) << 4;
        }
    } else if (T == 3 || T == 7) {  // Q4_1, Q5_1 (QI41 in kernels.cu): value d q + m, so m here is minus the block's m
        uint r = (sub & 3) * 8, p = b + (T == 3 ? 20 : 24) * (sub >> 2), dm = U32(uint64_t(w) + p).v[0], sh = r < 16 ? 0 : 4;
        d = h2f(dm & 0xFFFF); m = -h2f(dm >> 16);
        v = ld8(w, p + (T == 3 ? 4 : 8) + (r & 15));
        lo = (v.x >> sh) & 0x0F0F0F0Fu; hi = (v.y >> sh) & 0x0F0F0F0Fu;
        if (T == 7) {
            uint qh = U32(uint64_t(w) + p + 4).v[0] >> r;
            lo |= (((qh & 15) * 0x00204081u) & 0x01010101u) << 4; hi |= ((((qh >> 4) & 15) * 0x00204081u) & 0x01010101u) << 4;
        }
    } else if (T == 2 || T == 6) {  // Q4_0, Q5_0 (QI40 in kernels.cu): 2-aligned blocks of 18 / 22, codes minus 8 / 16
        uint r = (sub & 3) * 8, p = b + (T == 2 ? 18 : 22) * (sub >> 2), sh = r < 16 ? 0 : 4, off = T == 2 ? 0x08080808u : 0x10101010u;
        d = ldh(w, p);
        v = ld8(w, p + (T == 2 ? 2 : 6) + (r & 15));
        lo = (v.x >> sh) & 0x0F0F0F0Fu; hi = (v.y >> sh) & 0x0F0F0F0Fu;
        if (T == 6) {
            uint qh = ld32(w, p + 2) >> r;
            lo |= (((qh & 15) * 0x00204081u) & 0x01010101u) << 4; hi |= ((((qh >> 4) & 15) * 0x00204081u) & 0x01010101u) << 4;
        }
        lo = vsub4(lo, off); hi = vsub4(hi, off);
    } else {  // Q6_K
        uint e = sub * 8, n = e >> 7, r = e & 127, qt = r >> 5, k = r & 31, ns = 4 * (qt >> 1), hs = 2 * qt;
        d = ldh(w, b + 208) * float(sb(u8_(w, b + 192 + 8 * n + (k >> 4) + 2 * qt)));
        uvec2 l = ld8(w, b + 64 * n + (qt & 1) * 32 + k), h = ld8(w, b + 128 + 32 * n + k);
        lo = vsub4(((l.x >> ns) & 0x0F0F0F0Fu) | ((h.x >> hs) & 0x03030303u) << 4, 0x20202020u);
        hi = vsub4(((l.y >> ns) & 0x0F0F0F0Fu) | ((h.y >> hs) & 0x03030303u) << 4, 0x20202020u);
    }
}

// IQ2_XXS (16), IQ2_XS (17), IQ2_S (22), IQ3_XXS (18), IQ3_S (21): grid bytes of sub-block l of block ib (4 in g0,
// 4 in g1), their 8 sign bits and the scale.
const bool IQG = T == 16 || T == 17 || T == 22 || T == 18 || T == 21;
// ksigns_iq2xs[i]: the 7 sign bits i and their parity as bit 7, computed instead of a table load.
uint ksign(uint i) { return i | (bitCount(i) & 1) << 7; }
void iq_grid(U8 w, uint b, uint ib, uint l, out uint g0, out uint g1, out uint sg, out float d) {
    if (T == 16 || T == 17 || T == 22) {
        uint64_t g;
        if (T == 16) {
            uint aux = ld32(w, b + 6 + 8 * ib);
            g = iq2xxs_grid[u8_(w, b + 2 + 8 * ib + l)];
            sg = ksign((aux >> (7 * l)) & 127);
            d = ldh(w, b) * (0.5 + float(aux >> 28)) * 0.25;
        } else {
            uint sc = u8_(w, b + (T == 22 ? 74 : 66) + ib);
            if (T == 17) {
                uint k = ld16(w, b + 2 + 2 * (4 * ib + l));
                g = iq2xs_grid[k & 511];
                sg = ksign(k >> 9);
            } else {
                g = IQ2S_GRID[u8_(w, b + 2 + 4 * ib + l) | ((u8_(w, b + 66 + ib) << (8 - 2 * l)) & 0x300)];
                sg = u8_(w, b + 34 + 4 * ib + l);
            }
            d = ldh(w, b) * (0.5 + float(l < 2 ? sc & 15 : sc >> 4)) * 0.25;
        }
        g0 = uint(g); g1 = uint(g >> 32);
    } else {
        uint qq = ld16(w, b + 2 + 8 * ib + 2 * l);
        if (T == 18) {
            uint aux = ld32(w, b + 66 + 4 * ib);
            d = ldh(w, b) * (0.5 + float(aux >> 28)) * 0.5;
            sg = ksign((aux >> (7 * l)) & 127);
            g0 = IQ3XXS_GRID[qq & 255]; g1 = IQ3XXS_GRID[qq >> 8];
        } else {
            uint hb = u8_(w, b + 66 + ib);
            sg = u8_(w, b + 74 + 4 * ib + l);
            d = ldh(w, b) * float(1 + 2 * ((u8_(w, b + 106 + ib / 2) >> (4 * (ib & 1))) & 15));
            g0 = IQ3S_GRID[(qq & 255) | ((hb << (8 - 2 * l)) & 256)];
            g1 = IQ3S_GRID[(qq >> 8) | ((hb << (7 - 2 * l)) & 256)];
        }
    }
}
// The 4 bytes of g, negated where bit j of s is set (j < 4), as apply_signs in kernels.cu: ~g + 1 per byte, one
// 32-bit add since no grid byte is 0 (no carries).
uint apply_signs(uint g, uint s) { uint n = (s * 0x00204081u) & 0x01010101u; return (g ^ (n * 0xFFu)) + n; }

// IQ4_XS (23) or IQ4_NL (20, 8 blocks of 18): scale and byte offset of the codes of values [8 sub, 8 sub + 8).
void iq4_at(U8 w, uint b, uint sub, out uint o, out float d) {
    uint ib = sub >> 2, r = (sub & 3) * 8;
    if (T == 23) {
        uvec2 hd = ld8(w, b);  // d, scales_h, scales_l
        uint ls = ((hd.y >> (4 * ib)) & 15) | ((hd.x >> (16 + 2 * ib)) & 3) << 4;
        d = h2f(hd.x & 0xFFFF) * float(int(ls) - 32);
        o = b + 8 + 16 * ib + (r & 15);
    } else {
        uint p = b + 18 * ib;
        d = ldh(w, p);
        o = p + 2 + (r & 15);
    }
}

// Values [8 sub, 8 sub + 8) of the quantized super-block at byte b as value i = d * q[i] - m with q[i] an int8
// (QI<T> in kernels.cu).
void qi8(U8 w, uint b, uint sub, out int q[8], out float d, out float m) {
    m = 0.0;
    uint ib = sub >> 2, l = sub & 3;
    if (WORDS) {
        uint lo, hi;
        qw_k(w, b, sub, lo, hi, d, m);
        [[unroll]] for (uint i = 0; i < 4; i++) { q[i] = sb(lo >> (8 * i)); q[i + 4] = sb(hi >> (8 * i)); }
    } else if (T == 19 || T == 29) {  // IQ1_S, IQ1_M: dl * (g +- 1/8) = (dl / 8) * (8 g +- 1)
        uint idx; float dl; bool neg;
        iq1_sub(w, b, ib, l, idx, dl, neg);
        uint64_t g = iq1s_grid[idx];
        d = dl * 0.125;
        [[unroll]] for (uint j = 0; j < 8; j++) q[j] = 8 * sb(uint(g >> (8 * j))) + (neg ? -1 : 1);
    } else if (IQG) {
        uint g0, g1, sg;
        iq_grid(w, b, ib, l, g0, g1, sg, d);
        [[unroll]] for (uint j = 0; j < 8; j++) q[j] = sgn(j < 4 ? g0 : g1, sg, j);
    } else if (T == 42) {  // Q2_0, 4 blocks of 18: f16 d, then 2-bit codes (value j at bits 2 (j % 4) of byte j / 4), (code - 1) d
        uint p = b + 18 * (sub >> 3), c = ld16(w, p + 2 + 2 * (sub & 7));
        d = ldh(w, p);
        uint l = vsub4(spread2(c), 0x01010101u), h = vsub4(spread2(c >> 8), 0x01010101u);
        [[unroll]] for (uint i = 0; i < 4; i++) { q[i] = sb(l >> (8 * i)); q[i + 4] = sb(h >> (8 * i)); }
    } else if (T == 34) {  // TQ1_0: qs[48] five trits a byte, qh[4] four, f16 d at 52
        uint e = sub * 8;
        d = ldh(w, b + 52);
        if (e < 160) {
            uint n = e >> 5, m = e & 31;
            [[unroll]] for (uint i = 0; i < 8; i++) q[i] = tq1_trit(u8_(w, b + m + i), n);
        } else if (e < 240) {
            uint r = e - 160, n = r >> 4, m = r & 15;
            [[unroll]] for (uint i = 0; i < 8; i++) q[i] = tq1_trit(u8_(w, b + 32 + m + i), n);
        } else {
            uint r = e - 240;
            [[unroll]] for (uint i = 0; i < 8; i++) { uint li = r + i; q[i] = tq1_trit(u8_(w, b + 48 + (li & 3)), li >> 2); }
        }
    } else if (T == 143) {  // PTQ1_0, 2 blocks of 28: qs[24] five trits a byte, qh[2] four, f16 d at 26
        uint p = b + 28 * (sub >> 4), e = (sub & 15) * 8;
        d = ldh(w, p + 26);
        // trit4 with a per-invocation mask and multiplier (functions of sub only). Elements 120..127 are trits 0..3
        // of bytes 24 and 25, interleaved: the word at 24 masked to byte 24 (25 after the shift) is multiplied by
        // 3^n in each 16-bit lane at once (1 | 3 << 16, then 9 | 27 << 16), and the & 0x00ff00ff after the product
        // takes each mod 256. The same integers as tq1_trit, with no tail decode for the whole subgroup to wait on.
        bool t = e >= 120;
        uint n = e < 80 ? e >> 4 : (e - 80) >> 3, p0 = tq_pow3(n);
        uint mk = t ? 0xffu : 0x00ff00ffu, pl = t ? 0x00030001u : p0, ph = t ? 0x001b0009u : p0;
        uint ol = p + (t ? 24 : e < 80 ? (e & 15) : 16), oh = t ? ol : ol + 4;
        uint lo = trit4(ld32(w, ol), mk, pl), hi = trit4(ld32(w, oh), mk, ph);
        [[unroll]] for (uint i = 0; i < 8; i++) q[i] = int(((i < 4 ? lo : hi) >> (8 * (i & 3))) & 3u) - 1;
    } else if (T == 35) {  // TQ2_0: 64 bytes of 2-bit codes, f16 d at 64; value (code - 1) d
        uint e = sub * 8, j = e >> 7, l = (e >> 5) & 3, m = e & 31;
        d = ldh(w, b + 64);
        [[unroll]] for (uint i = 0; i < 8; i++) q[i] = int((u8_(w, b + 32 * j + m + i) >> (2 * l)) & 3) - 1;
    } else if (T == 40) {  // NVFP4, 4 blocks of 36: 4 UE4M3 scales, then 32 code bytes; byte 8 s + j holds values 16 s + j, 16 s + 8 + j
        uint p = b + 36 * (sub >> 3), s = (sub & 7) >> 1, sh = 4 * (sub & 1);
        d = ue4m3(u8_(w, p + s));
        U32 u = U32(uint64_t(w) + p + 4 + 8 * s);
        uvec2 v = uvec2(u.v[0], u.v[1]);
        [[unroll]] for (uint i = 0; i < 8; i++) q[i] = fp4_lut(((i < 4 ? v.x : v.y) >> (8 * (i & 3) + sh)) & 15);
    } else if (T == 39) {  // MXFP4, 8 blocks of 17: an E8M0 scale, then 16 code bytes; byte 1 + j holds values j, 16 + j
        // A device that flushes f32 subnormals in arithmetic gives 0 for e 0 and 1 (values below 2^-123); the codes
        // are integers here (the MMQ paths dot them with 8-bit activations), so the halving cannot move into them.
        uint llo, lhi;
        mxfp4_decode(w, b, sub, llo, lhi, d);
        [[unroll]] for (uint i = 0; i < 4; i++) { q[i] = sb(llo >> (8u * i)); q[i + 4] = sb(lhi >> (8u * i)); }
    } else {  // IQ4_XS (23), IQ4_NL (20, 8 blocks of 18)
        uint r = l * 8, o;
        iq4_at(w, b, sub, o, d);
        uvec2 v = ld8(w, o);
        [[unroll]] for (uint i = 0; i < 8; i++) q[i] = iq4_lut(((i < 4 ? v.x : v.y) >> (8 * (i & 3) + (r < 16 ? 0 : 4))) & 15);
    }
}

// qi8 with the values packed in lo, hi (calling qw_k directly for the WORDS types trips glslc's optimizer).
void qw(U8 w, uint b, uint sub, out uint lo, out uint hi, out float d, out float m) {
    if (IQG) {
        uint g0, g1, sg;
        m = 0.0;
        iq_grid(w, b, sub >> 2, sub & 3, g0, g1, sg, d);
        lo = apply_signs(g0, sg & 15); hi = apply_signs(g1, sg >> 4);
        return;
    }
    if (T == 42) {  // Q2_0 as QI<42>: the 8 codes spread to bytes, minus 1 per byte (code 0 wraps to -1)
        uint p0 = b + 18 * (sub >> 3), q = ld16(w, p0 + 2 + 2 * (sub & 7));
        d = ldh(w, p0); m = 0.0;
        lo = vsub4(spread2(q), 0x01010101u); hi = vsub4(spread2(q >> 8), 0x01010101u);
        return;
    }
    if (T == 39) { m = 0.0; mxfp4_decode(w, b, sub, lo, hi, d); return; }
#ifdef SHARED_TABLES
    if (T == 20 || T == 23) {  // two codes a table lookup
        uint o;
        m = 0.0;
        iq4_at(w, b, sub, o, d);
        uvec2 v = ld8(w, o);
        uint sh = (sub & 3) < 2 ? 0 : 4, a = (v.x >> sh) & 0x0F0F0F0Fu, c = (v.y >> sh) & 0x0F0F0F0Fu;
        lo = s_iq4[(a & 15u) | ((a >> 4) & 0xF0u)] | s_iq4[((a >> 16) & 15u) | ((a >> 20) & 0xF0u)] << 16;
        hi = s_iq4[(c & 15u) | ((c >> 4) & 0xF0u)] | s_iq4[((c >> 16) & 15u) | ((c >> 20) & 0xF0u)] << 16;
        return;
    }
    if (T == 40) {  // NVFP4: two codes a table lookup
        uint p = b + 36u * (sub >> 3u), s = (sub >> 1u) & 3u, sh = (sub & 1u) * 4u;
        m = 0.0;
        d = ue4m3(u8_(w, p + s));
        uvec2 v = ld8(w, p + 4u + 8u * s);
        uint a = (v.x >> sh) & 0x0F0F0F0Fu, c = (v.y >> sh) & 0x0F0F0F0Fu;
        lo = s_iq4[(a & 15u) | ((a >> 4u) & 0xF0u)] | s_iq4[((a >> 16u) & 15u) | ((a >> 20u) & 0xF0u)] << 16u;
        hi = s_iq4[(c & 15u) | ((c >> 4u) & 0xF0u)] | s_iq4[((c >> 16u) & 15u) | ((c >> 20u) & 0xF0u)] << 16u;
        return;
    }
#endif
    int q[8];
    qi8(w, b, sub, q, d, m);
    lo = pack4(q[0], q[1], q[2], q[3]); hi = pack4(q[4], q[5], q[6], q[7]);
}

// Two adjacent 8-weight subs (sub even) with one decode of their shared header, scale and 16 weight bytes.
// d and m are the pair's (as qw(sub)); ldw only uses the scales of the first sub.
void qw2(U8 w, uint b, uint sub, out uint lo0, out uint hi0, out uint lo1, out uint hi1, out float d, out float m) {
    if (T == 12 || T == 13) {  // Q4_K, Q5_K: same j, h, scale and 32-byte chunk; pair is 16 contiguous bytes
        uint e = sub * 8, j = e >> 6, h = (e >> 5) & 1u, r = e & 31u, s, mi, bit = 2u * j + h;
        U32 u = U32(uint64_t(w) + b);
        uint sh = 8u * (bit & 3u), sa = (u.v[1] >> sh) & 255u, sc = (u.v[2] >> sh) & 255u, se = (u.v[3] >> sh) & 255u, dm = u.v[0];
        if (bit < 4u) { s = sa & 63u; mi = sc & 63u; }
        else { s = (se & 15u) | (sa >> 6) << 4; mi = (se >> 4) | (sc >> 6) << 4; }
        d = h2f(dm & 0xFFFFu) * float(s); m = h2f(dm >> 16) * float(mi);
        uint o = b + (T == 12 ? 16u : 48u) + 32u * j + r;
        uvec2 v0 = ld8(w, o), v1 = ld8(w, o + 8u);
        lo0 = (v0.x >> (4u * h)) & 0x0F0F0F0Fu; hi0 = (v0.y >> (4u * h)) & 0x0F0F0F0Fu;
        lo1 = (v1.x >> (4u * h)) & 0x0F0F0F0Fu; hi1 = (v1.y >> (4u * h)) & 0x0F0F0F0Fu;
        if (T == 13) {
            uvec2 q0 = ld8(w, b + 16u + r), q1 = ld8(w, b + 24u + r);
            lo0 |= ((q0.x >> bit) & 0x01010101u) << 4; hi0 |= ((q0.y >> bit) & 0x01010101u) << 4;
            lo1 |= ((q1.x >> bit) & 0x01010101u) << 4; hi1 |= ((q1.y >> bit) & 0x01010101u) << 4;
        }
        return;
    }
    if (T == 8) {  // Q8_0: one block, same scale, 16 contiguous qs bytes
        uint p = b + 34u * (sub >> 2), ci = sub & 3u;
        d = ldh(w, p); m = 0.0;
        uvec2 v0 = ld8a(uint64_t(w) + p + 2u + ci * 8u), v1 = ld8a(uint64_t(w) + p + 10u + ci * 8u);
        lo0 = v0.x; hi0 = v0.y; lo1 = v1.x; hi1 = v1.y;
        return;
    }
    if (T == 2 || T == 6) {  // Q4_0, Q5_0: same block, scale, nibble half and 16 contiguous qs bytes
        uint r = (sub & 3u) * 8u, p = b + (T == 2 ? 18u : 22u) * (sub >> 2), sh = r < 16u ? 0u : 4u, off = T == 2 ? 0x08080808u : 0x10101010u;
        d = ldh(w, p); m = 0.0;
        uint o = p + (T == 2 ? 2u : 6u) + (r & 15u);
        uvec2 v0 = ld8a(uint64_t(w) + o), v1 = ld8a(uint64_t(w) + o + 8u);
        lo0 = (v0.x >> sh) & 0x0F0F0F0Fu; hi0 = (v0.y >> sh) & 0x0F0F0F0Fu;
        lo1 = (v1.x >> sh) & 0x0F0F0F0Fu; hi1 = (v1.y >> sh) & 0x0F0F0F0Fu;
        if (T == 6) {
            uint qh = ld32(w, p + 2u) >> r;
            lo0 |= (((qh & 15u) * 0x00204081u) & 0x01010101u) << 4;
            hi0 |= ((((qh >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 4;
            qh >>= 8;
            lo1 |= (((qh & 15u) * 0x00204081u) & 0x01010101u) << 4;
            hi1 |= ((((qh >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 4;
        }
        lo0 = vsub4(lo0, off); hi0 = vsub4(hi0, off); lo1 = vsub4(lo1, off); hi1 = vsub4(hi1, off);
        return;
    }
    if (T == 10) {  // Q2_K: same scale and 16 contiguous qs bytes
        uint e = sub * 8, n = e >> 7, r = e & 127u, j = r >> 5, r2 = r & 31u;
        uint s = u8_(w, b + n * 8u + j * 2u + (r2 >> 4));
        d = ldh(w, b + 80u) * float(s & 15u); m = ldh(w, b + 82u) * float(s >> 4);
        uint o = b + 16u + 32u * n + r2;
        uvec2 v0 = ld8(w, o), v1 = ld8(w, o + 8u);
        lo0 = (v0.x >> (2u * j)) & 0x03030303u; hi0 = (v0.y >> (2u * j)) & 0x03030303u;
        lo1 = (v1.x >> (2u * j)) & 0x03030303u; hi1 = (v1.y >> (2u * j)) & 0x03030303u;
        return;
    }
    if (T == 39) {  // MXFP4: same block, scale and 16 contiguous code bytes; the same nibble half for the pair
        uint l = sub & 3u, p = b + 17u * (sub >> 2u), e = u8_(w, p);
        d = uintBitsToFloat(e < 2u ? 0x00200000u << e : (e - 1u) << 23u); m = 0.0;
        uint sh = (l >> 1) * 4u;
        mxfp4_nibbles(ld8a(uint64_t(w) + p + 1u), sh, lo0, hi0);
        mxfp4_nibbles(ld8a(uint64_t(w) + p + 9u), sh, lo1, hi1);
        return;
    }
    if (T == 3 || T == 7) {  // Q4_1, Q5_1: same block d, m and 16 contiguous qs bytes
        uint r = (sub & 3u) * 8u, p = b + (T == 3 ? 20u : 24u) * (sub >> 2u), sh = r < 16u ? 0u : 4u;
        d = ldh(w, p); m = -h2f(ld16(w, p + 2u));
        uint o = p + (T == 3 ? 4u : 8u) + (r & 15u);
        uvec2 v0 = ld8(w, o), v1 = ld8(w, o + 8u);
        lo0 = (v0.x >> sh) & 0x0F0F0F0Fu; hi0 = (v0.y >> sh) & 0x0F0F0F0Fu;
        lo1 = (v1.x >> sh) & 0x0F0F0F0Fu; hi1 = (v1.y >> sh) & 0x0F0F0F0Fu;
        if (T == 7) {
            uint qh = ld32(w, p + 4u) >> r;
            lo0 |= (((qh & 15u) * 0x00204081u) & 0x01010101u) << 4;
            hi0 |= ((((qh >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 4;
            qh >>= 8;
            lo1 |= (((qh & 15u) * 0x00204081u) & 0x01010101u) << 4;
            hi1 |= ((((qh >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 4;
        }
        return;
    }
    if (T == 11) {  // Q3_K: same n, j, scale and 16 contiguous low/high bytes
        uint e = sub * 8u, n = e >> 7, r = e & 127u, j = r >> 5, i0 = r & 31u, is = n * 8u + j * 2u + (i0 >> 4u), sc = b + 96u;
        uint low = (u8_(w, sc + (is & 7u)) >> ((is & 8u) >> 1u)) & 15u;
        uint hs = (u8_(w, sc + 8u + (is & 3u)) >> (2u * (is >> 2u))) & 3u, hb = 4u * n + j;
        d = ldh(w, b + 108u) * float(int(low | hs << 4) - 32); m = 0.0;
        uvec2 h0 = ld8(w, b + i0), h1 = ld8(w, b + i0 + 8u);
        uvec2 v0 = ld8(w, b + 32u + 32u * n + i0), v1 = ld8(w, b + 32u + 32u * n + i0 + 8u);
        lo0 = vsub4(((v0.x >> (2u * j)) & 0x03030303u) | ((h0.x >> hb) & 0x01010101u) << 2, 0x04040404u);
        hi0 = vsub4(((v0.y >> (2u * j)) & 0x03030303u) | ((h0.y >> hb) & 0x01010101u) << 2, 0x04040404u);
        lo1 = vsub4(((v1.x >> (2u * j)) & 0x03030303u) | ((h1.x >> hb) & 0x01010101u) << 2, 0x04040404u);
        hi1 = vsub4(((v1.y >> (2u * j)) & 0x03030303u) | ((h1.y >> hb) & 0x01010101u) << 2, 0x04040404u);
        return;
    }
    if (T == 14) {  // Q6_K: same n, qt, scale and d; 16 contiguous low and high bytes
        uint e = sub * 8u, n = e >> 7, r = e & 127u, qt = r >> 5, k = r & 31u, ns = 4u * (qt >> 1), hs = 2u * qt;
        d = ldh(w, b + 208u) * float(sb(u8_(w, b + 192u + 8u * n + (k >> 4) + 2u * qt))); m = 0.0;
        uint lp = b + 64u * n + (qt & 1u) * 32u + k, hp = b + 128u + 32u * n + k;
        uvec2 l0 = ld8(w, lp), l1 = ld8(w, lp + 8u), h0 = ld8(w, hp), h1 = ld8(w, hp + 8u);
        lo0 = vsub4(((l0.x >> ns) & 0x0F0F0F0Fu) | ((h0.x >> hs) & 0x03030303u) << 4, 0x20202020u);
        hi0 = vsub4(((l0.y >> ns) & 0x0F0F0F0Fu) | ((h0.y >> hs) & 0x03030303u) << 4, 0x20202020u);
        lo1 = vsub4(((l1.x >> ns) & 0x0F0F0F0Fu) | ((h1.x >> hs) & 0x03030303u) << 4, 0x20202020u);
        hi1 = vsub4(((l1.y >> ns) & 0x0F0F0F0Fu) | ((h1.y >> hs) & 0x03030303u) << 4, 0x20202020u);
        return;
    }
    if (T == 16) {  // IQ2_XXS: same block, grid scale and aux word; 2 contiguous qs bytes
        uint ib = sub >> 2u, l = sub & 3u, aux = ld32(w, b + 6u + 8u * ib);
        d = ldh(w, b) * (0.5 + float(aux >> 28)) * 0.25; m = 0.0;
        uint64_t g0 = iq2xxs_grid[u8_(w, b + 2u + 8u * ib + l)], g1 = iq2xxs_grid[u8_(w, b + 3u + 8u * ib + l)];
        uint s0 = ksign((aux >> (7u * l)) & 127u), s1 = ksign((aux >> (7u * (l + 1u))) & 127u);
        lo0 = apply_signs(uint(g0), s0 & 15u); hi0 = apply_signs(uint(g0 >> 32), s0 >> 4u);
        lo1 = apply_signs(uint(g1), s1 & 15u); hi1 = apply_signs(uint(g1 >> 32), s1 >> 4u);
        return;
    }
    if (T == 17) {  // IQ2_XS: same block and scale; two 16-bit code/scale words
        uint ib = sub >> 2u, l = sub & 3u, kk = ld32(w, b + 2u + 2u * (4u * ib + l)), sc = u8_(w, b + 66u + ib);
        d = ldh(w, b) * (0.5 + float(l < 2u ? sc & 15u : sc >> 4)) * 0.25; m = 0.0;
        uint k0 = kk & 0xFFFFu, k1 = kk >> 16;
        uint64_t g0 = iq2xs_grid[k0 & 511u], g1 = iq2xs_grid[k1 & 511u];
        uint s0 = ksign(k0 >> 9u), s1 = ksign(k1 >> 9u);
        lo0 = apply_signs(uint(g0), s0 & 15u); hi0 = apply_signs(uint(g0 >> 32), s0 >> 4u);
        lo1 = apply_signs(uint(g1), s1 & 15u); hi1 = apply_signs(uint(g1 >> 32), s1 >> 4u);
        return;
    }
    if (T == 20 || T == 23) {  // IQ4_NL, IQ4_XS: same block scale; low then high nibble from 16 contiguous bytes
        uint ib = sub >> 2u, sh = (sub & 2u) * 2u, o;
        if (T == 23) {
            uvec2 hd = ld8(w, b);
            uint ls = ((hd.y >> (4u * ib)) & 15u) | ((hd.x >> (16u + 2u * ib)) & 3u) << 4;
            d = h2f(hd.x & 0xFFFFu) * float(int(ls) - 32);
            o = b + 8u + 16u * ib;
        } else {
            uint p = b + 18u * ib;
            d = ldh(w, p);
            o = p + 2u;
        }
        m = 0.0;
        uvec2 v0 = ld8(w, o), v1 = ld8(w, o + 8u);
        iq4_nibbles(v0, sh, lo0, hi0);
        iq4_nibbles(v1, sh, lo1, hi1);
        return;
    }
    if (T == 22) {  // IQ2_S: same block, hb, scale and d; 2 contiguous qs and sign bytes
        uint ib = sub >> 2u, l = sub & 3u, hb = u8_(w, b + 66u + ib), sc = u8_(w, b + 74u + ib);
        d = ldh(w, b) * (0.5 + float(l < 2u ? sc & 15u : sc >> 4)) * 0.25; m = 0.0;
        uint i0 = u8_(w, b + 2u + sub) | ((hb << (8u - 2u * l)) & 0x300u);
        uint i1 = u8_(w, b + 3u + sub) | ((hb << (6u - 2u * l)) & 0x300u);
        uint64_t g0 = IQ2S_GRID[i0], g1 = IQ2S_GRID[i1];
        uint s0 = u8_(w, b + 34u + sub), s1 = u8_(w, b + 35u + sub);
        lo0 = apply_signs(uint(g0), s0 & 15u); hi0 = apply_signs(uint(g0 >> 32), s0 >> 4u);
        lo1 = apply_signs(uint(g1), s1 & 15u); hi1 = apply_signs(uint(g1 >> 32), s1 >> 4u);
        return;
    }
    if (T == 21) {  // IQ3_S: same block, hb, scale and d; 4 contiguous qs bytes and 2 sign bytes
        uint ib = sub >> 2u, l = sub & 3u, kk = ld32(w, b + 2u + 2u * sub), hb = u8_(w, b + 66u + ib);
        d = ldh(w, b) * float(1 + 2 * ((u8_(w, b + 106u + ib / 2u) >> (4u * (ib & 1u))) & 15)); m = 0.0;
        uint q0 = kk & 0xFFFFu, q1 = kk >> 16;
        uint i00 = (q0 & 255u) | ((hb << (8u - 2u * l)) & 256u), i01 = (q0 >> 8) | ((hb << (7u - 2u * l)) & 256u);
        uint i10 = (q1 & 255u) | ((hb << (6u - 2u * l)) & 256u), i11 = (q1 >> 8) | ((hb << (5u - 2u * l)) & 256u);
        uint s0 = u8_(w, b + 74u + sub), s1 = u8_(w, b + 75u + sub);
        lo0 = apply_signs(IQ3S_GRID[i00], s0 & 15u); hi0 = apply_signs(IQ3S_GRID[i01], s0 >> 4u);
        lo1 = apply_signs(IQ3S_GRID[i10], s1 & 15u); hi1 = apply_signs(IQ3S_GRID[i11], s1 >> 4u);
        return;
    }
    if (T == 40) {  // NVFP4: same block, scale and 8 code bytes; low then high nibble
        uint p = b + 36u * (sub >> 3u), s = (sub >> 1u) & 3u;
        d = ue4m3(u8_(w, p + s)); m = 0.0;
        uvec2 v = ld8(w, p + 4u + 8u * s);
        mxfp4_nibbles(v, 0u, lo0, hi0);
        mxfp4_nibbles(v, 4u, lo1, hi1);
        return;
    }
    if (T == 42) {  // Q2_0: same d block; 4 contiguous code bytes for the pair
        uint p = b + 18u * (sub >> 3u);
        d = ldh(w, p); m = 0.0;
        uint c = ld32(w, p + 2u + 2u * (sub & 7u));
        lo0 = vsub4(spread2(c & 0xFFu), 0x01010101u); hi0 = vsub4(spread2((c >> 8) & 0xFFu), 0x01010101u);
        lo1 = vsub4(spread2((c >> 16) & 0xFFu), 0x01010101u); hi1 = vsub4(spread2(c >> 24), 0x01010101u);
        return;
    }
    if (T == 18) {  // IQ3_XXS: same ib, aux word, scale and sign; 4 contiguous qs bytes
        uint ib = sub >> 2u, l = sub & 3u, kk = ld32(w, b + 2u + 8u * ib + 2u * l), aux = ld32(w, b + 66u + 4u * ib);
        d = ldh(w, b) * (0.5 + float(aux >> 28)) * 0.5; m = 0.0;
        uint q0 = kk & 0xFFFFu, q1 = kk >> 16;
        uint s0 = ksign((aux >> (7u * l)) & 127u), s1 = ksign((aux >> (7u * (l + 1u))) & 127u);
        lo0 = apply_signs(IQ3XXS_GRID[q0 & 255u], s0 & 15u); hi0 = apply_signs(IQ3XXS_GRID[q0 >> 8], s0 >> 4u);
        lo1 = apply_signs(IQ3XXS_GRID[q1 & 255u], s1 & 15u); hi1 = apply_signs(IQ3XXS_GRID[q1 >> 8], s1 >> 4u);
        return;
    }
    if (T == 19) {  // IQ1_S: same ib, qh, scale and sign; 2 contiguous grid indices
        uint ib = sub >> 2u, l = sub & 3u, qh = ld16(w, b + 34u + 2u * ib);
        uint idx0 = u8_(w, b + 2u + 4u * ib + l) | ((qh >> (3u * l)) & 7u) << 8u;
        uint idx1 = u8_(w, b + 3u + 4u * ib + l) | ((qh >> (3u * (l + 1u))) & 7u) << 8u;
        d = ldh(w, b) * float(2 * ((qh >> 12u) & 7u) + 1u) * 0.125; m = 0.0;
        uint64_t g0 = iq1s_grid[idx0], g1 = iq1s_grid[idx1];
        int e0 = (qh & 0x8000u) != 0u ? -1 : 1;
        lo0 = pack4(8 * sb(uint(g0)) + e0, 8 * sb(uint(g0 >> 8u)) + e0, 8 * sb(uint(g0 >> 16u)) + e0, 8 * sb(uint(g0 >> 24u)) + e0);
        hi0 = pack4(8 * sb(uint(g0 >> 32u)) + e0, 8 * sb(uint(g0 >> 40u)) + e0, 8 * sb(uint(g0 >> 48u)) + e0, 8 * sb(uint(g0 >> 56u)) + e0);
        lo1 = pack4(8 * sb(uint(g1)) + e0, 8 * sb(uint(g1 >> 8u)) + e0, 8 * sb(uint(g1 >> 16u)) + e0, 8 * sb(uint(g1 >> 24u)) + e0);
        hi1 = pack4(8 * sb(uint(g1 >> 32u)) + e0, 8 * sb(uint(g1 >> 40u)) + e0, 8 * sb(uint(g1 >> 48u)) + e0, 8 * sb(uint(g1 >> 56u)) + e0);
        return;
    }
    if (T == 29) {  // IQ1_M: same ib, scale and sign; 2 contiguous grid indices and one qh byte
        uint ib = sub >> 2u, l = sub & 3u;
        uint s0 = ld16(w, b + 48u), s1 = ld16(w, b + 50u), s2 = ld16(w, b + 52u), s3 = ld16(w, b + 54u);
        float d0 = h2f((s0 >> 12u) | ((s1 >> 8u) & 0xF0u) | ((s2 >> 4u) & 0xF00u) | (s3 & 0xF000u));
        uint sc = ld16(w, b + 48u + 2u * (ib >> 1u)), hb = u8_(w, b + 32u + 2u * ib + (l >> 1u));
        uint q0 = hb & 15u, q1 = hb >> 4u;
        uint idx0 = u8_(w, b + 4u * ib + l) | (q0 & 7u) << 8u, idx1 = u8_(w, b + 4u * ib + l + 1u) | (q1 & 7u) << 8u;
        d = d0 * float(2 * ((sc >> (6u * (ib & 1u) + 3u * (l >> 1u))) & 7u) + 1u) * 0.125; m = 0.0;
        uint64_t g0 = iq1s_grid[idx0], g1 = iq1s_grid[idx1];
        int e0 = (q0 & 8u) != 0u ? -1 : 1, e1v = (q1 & 8u) != 0u ? -1 : 1;
        lo0 = pack4(8 * sb(uint(g0)) + e0, 8 * sb(uint(g0 >> 8u)) + e0, 8 * sb(uint(g0 >> 16u)) + e0, 8 * sb(uint(g0 >> 24u)) + e0);
        hi0 = pack4(8 * sb(uint(g0 >> 32u)) + e0, 8 * sb(uint(g0 >> 40u)) + e0, 8 * sb(uint(g0 >> 48u)) + e0, 8 * sb(uint(g0 >> 56u)) + e0);
        lo1 = pack4(8 * sb(uint(g1)) + e1v, 8 * sb(uint(g1 >> 8u)) + e1v, 8 * sb(uint(g1 >> 16u)) + e1v, 8 * sb(uint(g1 >> 24u)) + e1v);
        hi1 = pack4(8 * sb(uint(g1 >> 32u)) + e1v, 8 * sb(uint(g1 >> 40u)) + e1v, 8 * sb(uint(g1 >> 48u)) + e1v, 8 * sb(uint(g1 >> 56u)) + e1v);
        return;
    }
    qw(w, b, sub, lo0, hi0, d, m);
    float d1, m1;
    qw(w, b, sub + 1, lo1, hi1, d1, m1);
}

// Shuffle within a logical 32-lane warp (works on both wave32 and wave64).
uint shfl32(uint v, uint src) { return subgroupShuffle(v, W64 ? ((gl_SubgroupInvocationID & ~31u) | src) : src); }
// Bytes of the coalesced word stream held by each lane (w32 of a block, shifted to byte 0).
uint byte_at(uint w32, uint o) { return (shfl32(w32, o >> 2) >> ((o & 3u) * 8u)) & 255u; }
uint u16_at(uint w32, uint o) { return (shfl32(w32, o >> 2) >> ((o & 2u) * 8u)) & 0xFFFFu; }

// Warp-cooperative super-block dequantization for GEMV (all 32 lanes of the logical warp pass the same w and b, with sub = LANE).
// `full` is true for whole 256-element super-blocks; partial tail super-blocks keep the scalar per-lane path.
void qw_sb(U8 w, uint b, uint sub, bool full, out uint lo, out uint hi, out float d, out float m) {
    if (full && T == 39) {  // MXFP4: word loads and (with SHARED_TABLES) two codes a lookup
        m = 0.0;
        mxfp4_decode(w, b, sub, lo, hi, d);
        return;
    }
    if (full && T == 10 && ((uint64_t(w) + b) & 3ul) == 0ul) {
        // Q2_K (84 bytes = 21 uint32 words, 4-aligned): each lane loads one coalesced word, the rest by shuffles.
        uint raw = sub < 21u ? U32(uint64_t(w) + b).v[sub] : 0u;
        uint dm = shfl32(raw, 20u);
        uint n = sub >> 4, j = (sub >> 2) & 3u, r2 = (sub & 3) * 8u;
        uint s = u8_(w, b + n * 8u + j * 2u + (r2 >> 4));
        d = h2f(dm & 0xFFFFu) * float(s & 15u);
        m = h2f(dm >> 16) * float(s >> 4);
        uint q0 = 4u + 8u * n + (sub & 3u) * 2u;
        uint vx = shfl32(raw, q0), vy = shfl32(raw, q0 + 1u);
        lo = (vx >> (2u * j)) & 0x03030303u;
        hi = (vy >> (2u * j)) & 0x03030303u;
        return;
    }
    if (full && (T == 12 || T == 13) && ((uint64_t(w) + b) & 7ul) == 0ul) {
        // Q4_K/Q5_K: lanes 0..15 load the 16 unique qs chunks, 16..19 the header words, 20..23 Q5_K's qh chunks.
        uint j = sub >> 3, h = (sub >> 2) & 1u, ri = sub & 3u, bit = 2u * j + h;
        uvec2 qc = uvec2(0u); uint hdr = 0u; uvec2 hc = uvec2(0u);
        if (sub < 16u) qc = ld8(w, b + (T == 12 ? 16u : 48u) + 32u * (sub >> 2) + (sub & 3u) * 8u);
        else if (sub < 20u) hdr = U32(uint64_t(w) + b).v[sub - 16u];
        else if (T == 13 && sub < 24u) hc = ld8(w, b + 16u + (sub - 20u) * 8u);
        uint c = 4u * j + ri;
        uvec2 q = uvec2(shfl32(qc.x, c), shfl32(qc.y, c));
        uint h0 = shfl32(hdr, 16u), h1 = shfl32(hdr, 17u), h2 = shfl32(hdr, 18u), h3 = shfl32(hdr, 19u);
        uint sh = 8u * (bit & 3u), sa = (h1 >> sh) & 255u, sc = (h2 >> sh) & 255u, se = (h3 >> sh) & 255u;
        uint s, mi;
        if (bit < 4u) { s = sa & 63u; mi = sc & 63u; }
        else { s = (se & 15u) | (sa >> 6) << 4; mi = (se >> 4) | (sc >> 6) << 4; }
        d = h2f(h0 & 0xFFFFu) * float(s);
        m = h2f(h0 >> 16) * float(mi);
        lo = (q.x >> (4u * h)) & 0x0F0F0F0Fu;
        hi = (q.y >> (4u * h)) & 0x0F0F0F0Fu;
        if (T == 13) {
            uint cc = 20u + ri;
            uvec2 qh = uvec2(shfl32(hc.x, cc), shfl32(hc.y, cc));
            lo |= ((qh.x >> bit) & 0x01010101u) << 4;
            hi |= ((qh.y >> bit) & 0x01010101u) << 4;
        }
        return;
    }
    if (full && T == 8) {  // Q8_0: each lane owns a unique 8-byte qs chunk; arbitrary row alignment
        uint blk = sub >> 2, ci = sub & 3u, p = b + 34u * blk;
        d = ldh(w, p); m = 0.0;
        uvec2 v = ld8a(uint64_t(w) + p + 2u + ci * 8u);
        lo = v.x; hi = v.y;
        return;
    }
    if (full && (T == 2 || T == 6)) {
        // Q4_0/Q5_0: lanes 0..15 load the 16 unique qs chunks, 16..23 the block scales, 24..31 Q5_0's qh words.
        uint blk = sub >> 2, c = blk * 2u + (sub & 1u);
        uvec2 qc = uvec2(0u); uint draw = 0u, qhraw = 0u;
        if (sub < 16u) {
            uint bsz = T == 2 ? 18u : 22u, hsz = T == 2 ? 2u : 6u;
            qc = ld8a(uint64_t(w) + b + bsz * (sub >> 1) + hsz + (sub & 1u) * 8u);
        } else if (sub < 24u) {
            draw = ld16(w, b + (T == 2 ? 18u : 22u) * (sub - 16u));
        } else if (T == 6) {
            qhraw = ld32(w, b + 22u * (sub - 24u) + 2u);
        }
        uvec2 q = uvec2(shfl32(qc.x, c), shfl32(qc.y, c));
        uint sh = ((sub >> 1) & 1u) * 4u, off = T == 2 ? 0x08080808u : 0x10101010u;
        uint db = shfl32(draw, 16u + blk);
        d = h2f(db & 0xFFFFu); m = 0.0;
        lo = (q.x >> sh) & 0x0F0F0F0Fu; hi = (q.y >> sh) & 0x0F0F0F0Fu;
        if (T == 6) {
            uint qh = shfl32(qhraw, 24u + blk) >> ((sub & 3u) * 8u);
            lo |= (((qh & 15u) * 0x00204081u) & 0x01010101u) << 4;
            hi |= ((((qh >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 4;
        }
        lo = vsub4(lo, off); hi = vsub4(hi, off);
        return;
    }
    if (full && (T == 3 || T == 7)) {
        // Q4_1/Q5_1: lanes 0..15 load the 16 unique qs chunks, 16..23 the d/m words, 24..31 Q5_1's qh words.
        uint blk = sub >> 2, c = blk * 2u + (sub & 1u);
        uvec2 qc = uvec2(0u); uint hraw = 0u, qhraw = 0u;
        if (sub < 16u) {
            uint bsz = T == 3 ? 20u : 24u, hsz = T == 3 ? 4u : 8u;
            qc = ld8(w, b + bsz * (sub >> 1) + hsz + (sub & 1u) * 8u);
        } else if (sub < 24u) {
            hraw = ld32(w, b + (T == 3 ? 20u : 24u) * (sub - 16u));
        } else if (T == 7) {
            qhraw = ld32(w, b + 24u * (sub - 24u) + 4u);
        }
        uvec2 q = uvec2(shfl32(qc.x, c), shfl32(qc.y, c));
        uint sh = ((sub >> 1) & 1u) * 4u;
        uint dm = shfl32(hraw, 16u + blk);
        d = h2f(dm & 0xFFFFu); m = -h2f(dm >> 16);
        lo = (q.x >> sh) & 0x0F0F0F0Fu; hi = (q.y >> sh) & 0x0F0F0F0Fu;
        if (T == 7) {
            uint qh = shfl32(qhraw, 24u + blk) >> ((sub & 3u) * 8u);
            lo |= (((qh & 15u) * 0x00204081u) & 0x01010101u) << 4;
            hi |= ((((qh >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 4;
        }
        return;
    }
    if (full && (T == 20 || T == 23)) {
        // IQ4_NL/IQ4_XS: lanes 0..15 load the 16 unique 8-byte code chunks, 16..23 the block headers.
        uint ib = sub >> 2u, c = ib * 2u + (sub & 1u), sh = ((sub >> 1) & 1u) * 4u;
        uvec2 qc = uvec2(0u), hd = uvec2(0u); uint dh = 0u;
        if (sub < 16u) {
            qc = T == 23 ? ld8(w, b + 8u + 8u * sub) : ld8(w, b + 18u * (sub >> 1u) + 2u + 8u * (sub & 1u));
        } else if (T == 23 && sub < 24u) {
            hd = ld8(w, b + 8u * (sub - 16u));
        } else if (T == 20 && sub < 24u) {
            dh = ld16(w, b + 18u * (sub - 16u));
        }
        uvec2 q = uvec2(shfl32(qc.x, c), shfl32(qc.y, c));
        if (T == 23) {
            uvec2 h = uvec2(shfl32(hd.x, 16u + ib), shfl32(hd.y, 16u + ib));
            uint ls = ((h.y >> (4u * ib)) & 15u) | ((h.x >> (16u + 2u * ib)) & 3u) << 4;
            d = h2f(h.x & 0xFFFFu) * float(int(ls) - 32);
        } else {
            d = h2f(shfl32(dh, 16u + ib));
        }
        m = 0.0;
        iq4_nibbles(q, sh, lo, hi);
        return;
    }
    if (full && T == 42) {  // Q2_0 (72 bytes = 18/19 uint32 words from 4-aligned base)
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw = sub < 18u ? U32(base4).v[sub] : (sub == 18u && align_sh != 0u ? uint(U16(base4 + 72ul).v[0]) : 0u);
        uint next_raw = shfl32(raw, min(sub + 1u, 18u));
        uint w32 = align_sh == 0u ? raw : ((raw >> 16u) | (next_raw << 16u));
        uint ib = sub >> 3, l = sub & 7u, bo = 18u * ib;
        d = h2f(u16_at(w32, bo));
        uint c16 = u16_at(w32, bo + 2u + 2u * l);
        lo = vsub4(spread2(c16 & 0xFFu), 0x01010101u);
        hi = vsub4(spread2((c16 >> 8) & 0xFFu), 0x01010101u);
        return;
    }
    if (full && T == 17) {  // IQ2_XS (74 bytes = 19 uint32 words from 4-aligned base)
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw = sub < 18u ? U32(base4).v[sub]
            : (sub == 18u ? (align_sh == 0u ? uint(U16(base4 + 72ul).v[0]) : U32(base4).v[18]) : 0u);
        uint next_raw = shfl32(raw, min(sub + 1u, 18u));
        uint w32 = align_sh == 0u ? raw : ((raw >> 16u) | (next_raw << 16u));
        uint ib = sub >> 2, l = sub & 3u;
        uint k = u16_at(w32, 2u + 2u * sub), sc = byte_at(w32, 66u + ib);
        d = h2f(shfl32(w32, 0u) & 0xFFFFu) * (0.5 + float(l < 2u ? sc & 15u : sc >> 4u)) * 0.25;
        uint64_t g = iq2xs_grid[k & 511u];
        uint sg = ksign(k >> 9u);
        lo = apply_signs(uint(g), sg & 15u); hi = apply_signs(uint(g >> 32), sg >> 4u);
        return;
    }
    if (full && T == 22) {  // IQ2_S (82 bytes = 21 uint32 words from 4-aligned base)
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw = sub < 20u ? U32(base4).v[sub]
            : (sub == 20u ? (align_sh == 0u ? uint(U16(base4 + 80ul).v[0]) : U32(base4).v[20]) : 0u);
        uint next_raw = shfl32(raw, min(sub + 1u, 20u));
        uint w32 = align_sh == 0u ? raw : ((raw >> 16u) | (next_raw << 16u));
        uint ib = sub >> 2, l = sub & 3u;
        uint c = byte_at(w32, 2u + sub), sg = byte_at(w32, 34u + sub);
        uint hb = byte_at(w32, 66u + ib), sc = byte_at(w32, 74u + ib);
        uint idx = c | ((hb << (8u - 2u * l)) & 0x300u);
        uint64_t g = IQ2S_GRID[idx];
        d = h2f(shfl32(w32, 0u) & 0xFFFFu) * (0.5 + float(l < 2u ? sc & 15u : sc >> 4u)) * 0.25;
        lo = apply_signs(uint(g), sg & 15u); hi = apply_signs(uint(g >> 32), sg >> 4u);
        return;
    }
    if (full && T == 21) {  // IQ3_S (110 bytes = 28 uint32 words from 4-aligned base)
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw = sub < 27u ? U32(base4).v[sub]
            : (sub == 27u ? (align_sh == 0u ? uint(U16(base4 + 108ul).v[0]) : U32(base4).v[27]) : 0u);
        uint next_raw = shfl32(raw, min(sub + 1u, 27u));
        uint w32 = align_sh == 0u ? raw : ((raw >> 16u) | (next_raw << 16u));
        uint ib = sub >> 2, l = sub & 3u;
        uint qq = u16_at(w32, 2u + 2u * sub), hb = byte_at(w32, 66u + ib), sg = byte_at(w32, 74u + sub);
        uint sc = (byte_at(w32, 106u + (ib >> 1)) >> (4u * (ib & 1u))) & 15u;
        d = h2f(shfl32(w32, 0u) & 0xFFFFu) * float(1 + 2 * int(sc));
        uint i0 = (qq & 255u) | ((hb << (8u - 2u * l)) & 256u), i1 = (qq >> 8) | ((hb << (7u - 2u * l)) & 256u);
        lo = apply_signs(IQ3S_GRID[i0], sg & 15u); hi = apply_signs(IQ3S_GRID[i1], sg >> 4u);
        return;
    }
    if (full && T == 19) {  // IQ1_S (50 bytes = 13 uint32 words from 4-aligned base)
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw = sub < 13u ? U32(base4).v[sub] : 0u;
        uint next_raw = shfl32(raw, min(sub + 1u, 12u));
        float d0 = h2f((shfl32(raw, 0u) >> align_sh) & 0xFFFFu);
        uint w32 = align_sh == 0u ? ((raw >> 16u) | (next_raw << 16u)) : next_raw;
        uint ib = sub >> 2u, l = sub & 3u;
        uint q8 = (shfl32(w32, sub >> 2u) >> (8u * l)) & 255u;
        uint qh = (shfl32(w32, 8u + (ib >> 1u)) >> (16u * (ib & 1u))) & 0xFFFFu;
        d = d0 * float(2u * ((qh >> 12u) & 7u) + 1u) * 0.125;
        uint idx = q8 | (((qh >> (3u * l)) & 7u) << 8u);
        uint64_t g = iq1s_grid[idx];
        int delt = (qh & 0x8000u) != 0u ? -1 : 1;
        lo = pack4(8 * sb(uint(g)) + delt, 8 * sb(uint(g >> 8u)) + delt, 8 * sb(uint(g >> 16u)) + delt, 8 * sb(uint(g >> 24u)) + delt);
        hi = pack4(8 * sb(uint(g >> 32u)) + delt, 8 * sb(uint(g >> 40u)) + delt, 8 * sb(uint(g >> 48u)) + delt, 8 * sb(uint(g >> 56u)) + delt);
        return;
    }
    if (full && T == 16) {  // IQ2_XXS (66 bytes = 17 uint32 words from 4-aligned base)
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw = sub < 17u ? U32(base4).v[sub] : 0u;
        uint next_raw = shfl32(raw, min(sub + 1u, 16u));
        float d0 = h2f((shfl32(raw, 0u) >> align_sh) & 0xFFFFu);
        uint w32 = align_sh == 0u ? ((raw >> 16u) | (next_raw << 16u)) : next_raw;
        uint ib = sub >> 2u, l = sub & 3u;
        uint qs_b = (shfl32(w32, 2u * ib) >> (8u * l)) & 255u;
        uint aux = shfl32(w32, 2u * ib + 1u);
        uint64_t g = iq2xxs_grid[qs_b];
        uint sg = ksign((aux >> (7u * l)) & 127u);
        d = d0 * (0.5 + float(aux >> 28u)) * 0.25;
        lo = apply_signs(uint(g), sg & 15u);
        hi = apply_signs(uint(g >> 32u), sg >> 4u);
        return;
    }
    if (full && T == 11) {  // Q3_K (110 bytes = 28 uint32 words from 4-aligned base): 1 coalesced U32 load per lane + register shuffles
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw = U32(base4).v[min(sub, 27u)];
        uint next_raw = shfl32(raw, min(sub + 1u, 27u));
        uint w32 = align_sh == 0u ? raw : ((raw >> 16) | (next_raw << 16));
        uint n = sub >> 4, j = (sub >> 2) & 3u, hw = (sub & 3u) * 2u, is = sub >> 1, hb = 4u * n + j;
        uint sc_lo_w = shfl32(w32, 24u + ((is >> 2) & 1u)), sc_hi_w = shfl32(w32, 26u);
        uint low = (sc_lo_w >> (8u * (is & 3u) + ((is & 8u) >> 1))) & 15u;
        uint hs = (sc_hi_w >> (8u * (is & 3u) + 2u * (is >> 2))) & 3u;
        d = h2f(shfl32(w32, 27u) & 0xFFFFu) * float(int(low | (hs << 4)) - 32);
        uvec2 h = uvec2(shfl32(w32, hw), shfl32(w32, hw + 1u));
        uint vw = 8u + 8u * n + hw;
        uvec2 v = uvec2(shfl32(w32, vw), shfl32(w32, vw + 1u));
        lo = vsub4(((v.x >> (2u * j)) & 0x03030303u) | ((h.x >> hb) & 0x01010101u) << 2, 0x04040404u);
        hi = vsub4(((v.y >> (2u * j)) & 0x03030303u) | ((h.y >> hb) & 0x01010101u) << 2, 0x04040404u);
        return;
    }
    if (full && T == 14) {  // Q6_K (210 bytes = 53 uint32 words from 4-aligned base): 2 coalesced U32 loads per lane + register shuffles
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw0 = U32(base4).v[sub], raw1 = U32(base4).v[min(sub + 32u, 52u)];
        uint s0 = shfl32(raw0, min(sub + 1u, 31u)), s1 = shfl32(raw1, 0u);
        uint next0 = sub < 31u ? s0 : s1;
        uint next1 = shfl32(raw1, min(sub + 1u, 20u));
        uint w0 = align_sh == 0u ? raw0 : ((raw0 >> 16) | (next0 << 16));
        uint w1 = align_sh == 0u ? raw1 : ((raw1 >> 16) | (next1 << 16));
        uint n = sub >> 4, qt = (sub >> 2) & 3u, kw = (sub & 3u) * 2u, ns = 4u * (qt >> 1), hs = 2u * qt;
        uint sc_idx = 8u * n + ((sub >> 1) & 1u) + 2u * qt;
        uint sc_w = shfl32(w1, 16u + (sc_idx >> 2));
        d = h2f(shfl32(w1, 20u) & 0xFFFFu) * float(sb(sc_w >> (8u * (sc_idx & 3u))));
        uint lw = 16u * n + (qt & 1u) * 8u + kw, hw = 8u * n + kw;
        uvec2 l = uvec2(shfl32(w0, lw), shfl32(w0, lw + 1u));
        uvec2 h = uvec2(shfl32(w1, hw), shfl32(w1, hw + 1u));
        lo = vsub4(((l.x >> ns) & 0x0F0F0F0Fu) | ((h.x >> hs) & 0x03030303u) << 4, 0x20202020u);
        hi = vsub4(((l.y >> ns) & 0x0F0F0F0Fu) | ((h.y >> hs) & 0x03030303u) << 4, 0x20202020u);
        return;
    }
    if (full && T == 18) {  // IQ3_XXS (98 bytes = 25 uint32 words from 4-aligned base): 1 coalesced U32 load per lane + LDS grid
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw = U32(base4).v[min(sub, 24u)];
        uint next_raw = shfl32(raw, min(sub + 1u, 24u));
        float d0 = h2f((shfl32(raw, 0u) >> align_sh) & 0xFFFFu);
        uint w32 = align_sh == 0u ? ((raw >> 16) | (next_raw << 16)) : next_raw;
        uint ib = sub >> 2, l = sub & 3u;
        uint qq = (shfl32(w32, sub >> 1) >> ((sub & 1u) * 16u)) & 0xFFFFu;
        uint aux = shfl32(w32, 16u + ib);
        d = d0 * (0.5 + float(aux >> 28)) * 0.5;
        uint sg = ksign((aux >> (7u * l)) & 127u);
        uint g0 = IQ3XXS_GRID[qq & 255u], g1 = IQ3XXS_GRID[qq >> 8];
        lo = apply_signs(g0, sg & 15u); hi = apply_signs(g1, sg >> 4);
        return;
    }
    qw(w, b, sub, lo, hi, d, m);
}

// Codebook points of trellis step t of the 4 K code bytes at o (quant::tq_points; K 8 for TQ2_T, 6 TQK6, 7 TQK7).
void tq_points(U8 w, uint o, uint K, uint t, out uint pa, out uint pb) {
    uint s;
    if (K == 8) s = u8_(w, o + ((t + 31) & 31)) << 8 | u8_(w, o + t);
    else {
        uint off = (31 - t) * K, n = 4 * K, i = off >> 3;
        s = (u8_(w, o + i) | u8_(w, o + (i + 1) % n) << 8 | u8_(w, o + (i + 2) % n) << 16) >> (off & 7);
    }
    uint x = (s & 0x7FFFu) * 0x9E3779B1u;
    pa = x >> 21; pb = (x >> 10) & 2047u;
}

// Values [8 sub, 8 sub + 8) of the super-block at byte b (deq8<T> in kernels.cu; d * q - m is the same float).
void deq8(U8 w, uint b, uint sub, out float o[8]) {
    if (T >= 144 && T <= 146) {  // TQ2_T, TQK6, TQK7: two blocks of f16 d and 32 steps of 4 values; floats only
        uint K = T == 144 ? 8 : (T == 145 ? 6 : 7), bb = b + (sub >> 4) * (2 + 4 * K), t = (sub & 15) * 2;
        float d = ldh(w, bb);
        [[unroll]] for (uint i = 0; i < 2; i++) {
            uint pa, pb;
            tq_points(w, bb + 2, K, t + i, pa, pb);
            o[4 * i] = tq_lut[2 * pa] * d; o[4 * i + 1] = tq_lut[2 * pa + 1] * d;
            o[4 * i + 2] = tq_lut[2 * pb] * d; o[4 * i + 3] = tq_lut[2 * pb + 1] * d;
        }
    } else if (T == 0) {  // F32
        [[unroll]] for (uint i = 0; i < 8; i++) o[i] = F32(uint64_t(w)).v[b / 4 + 8 * sub + i];
    } else if (T == 30) {  // BF16
        uvec4 q = U32x4(uint64_t(w) + b + 16 * sub).v[0];  // rows of BF16 start 16-aligned (cols % 8 == 0)
        [[unroll]] for (uint i = 0; i < 4; i++) { o[2 * i] = uintBitsToFloat(q[i] << 16); o[2 * i + 1] = uintBitsToFloat(q[i] & 0xFFFF0000u); }
    } else if (T == 43) {  // F8_E4M3
        uvec2 v = ld8(w, b + sub * 8u);
        [[unroll]] for (uint i = 0; i < 8; i++) o[i] = f8_e4m3_to_f32(((i < 4 ? v.x : v.y) >> (8u * (i & 3u))) & 0xFFu);
    } else if (T == 141) {  // MXFP8 (never in a file), 8 blocks of 33: an E8M0 scale 2^(e - 127), then 32 E4M3 bytes
        // Blocks start at any byte, so the values are read bytewise. e = 0 is the subnormal 2^-127.
        uint p = b + 33 * (sub >> 2), o8 = p + 1 + (sub & 3) * 8, e = u8_(w, p);
        float d = uintBitsToFloat(e == 0u ? 0x00400000u : e << 23);
        [[unroll]] for (uint i = 0; i < 8; i++) o[i] = f8_e4m3_to_f32(u8_(w, o8 + i)) * d;
    } else {
        int q[8]; float d, m;
        qi8(w, b, sub, q, d, m);
        [[unroll]] for (uint i = 0; i < 8; i++) o[i] = d * float(q[i]) - m;
    }
}
