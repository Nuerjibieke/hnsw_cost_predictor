#include <cstdint>
#if defined(__AVX512VNNI__)
#include <immintrin.h>
#endif

// Query codes use an unsigned offset of 128. Subtract its contribution before
// applying the two FP32 scales. The Python wrapper bounds INT32 accumulation.
extern "C" void geocost_int8_scores(
    const int8_t* codes, const float* scales, const int32_t* sums,
    const uint8_t* query, const int64_t* ids, int n, int padded,
    float query_scale, float* output) {
    for (int i = 0; i < n; ++i) {
        const int64_t id = ids[i];
        const int8_t* row = codes + id * padded;
        int32_t dot = 0;
#if defined(__AVX512VNNI__)
        __m512i acc = _mm512_setzero_si512();
        for (int j = 0; j < padded; j += 64) {
            acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512(query + j),
                                     _mm512_loadu_si512(row + j));
        }
        dot = _mm512_reduce_add_epi32(acc);
#else
        for (int j = 0; j < padded; ++j) dot += int32_t(query[j]) * int32_t(row[j]);
#endif
        dot -= 128 * sums[id];
        output[i] = float(dot) * scales[id] * query_scale;
    }
}
