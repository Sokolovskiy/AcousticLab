// Standalone control: no model, calibration data, microphone, or radio required.
#include <cstdio>
#include <cstdint>
#include <cmath>
#include "dl_base_conv.hpp"
#include "dl_base_lut.hpp"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static void convolution(bool mixed) {
    alignas(16) int16_t input[8], weights16[64], output[8];
    alignas(16) int8_t weights8[64];
    alignas(16) int64_t bias[8];
    const int weight = mixed ? 127 : 32767;
    const int shift = mixed ? 12 : 19;
    const int64_t sum = int64_t(8) * 32767 * weight;
    const int64_t divisor = int64_t(1) << shift;
    const int64_t b = (divisor / 2 - 1 - sum % divisor + divisor) % divisor;
    for (int i = 0; i < 8; ++i) { input[i] = 32767; bias[i] = b; }
    for (int i = 0; i < 64; ++i) { weights8[i] = 127; weights16[i] = 32767; }
    dl::TensorBase x({1,1,1,8}, input, 0, dl::DATA_TYPE_INT16, false);
    dl::TensorBase w({1,1,8,8}, mixed ? static_cast<void*>(weights8) : static_cast<void*>(weights16), 0,
                     mixed ? dl::DATA_TYPE_INT8 : dl::DATA_TYPE_INT16, false);
    dl::TensorBase bt({8}, bias, 0, dl::DATA_TYPE_INT64, false);
    // The base API consumes packed S3 40-bit bias; model modules call this too.
    bt.reset_bias_layout(mixed ? dl::QUANT_TYPE_SYMM_W8A16 : dl::QUANT_TYPE_SYMM_16BIT, false);
    dl::TensorBase y({1,1,1,8}, output, shift, dl::DATA_TYPE_INT16, false);
    dl::base::Conv conv;
    conv(&x, &w, &bt, &y, dl::RUNTIME_MODE_SINGLE_CORE);
    const int exact = int((sum + b + divisor/2) / divisor);
    volatile float fp = float(sum) + float(b);
    int simulated = int(floorf(fp / float(divisor) + .5f));
    printf("MINIMAL {\"event\":\"conv\",\"mixed\":%d,\"sum\":%lld,\"bias\":%lld,\"shift\":%d,\"exact\":%d,\"float32\":%d,\"actual\":[",mixed,sum,b,shift,exact,simulated);
    for (int i = 0; i < 8; ++i) printf("%s%d",i ? "," : "",output[i]);
    printf("]}\n");
}

static void lookup() {
    auto* input = static_cast<int16_t*>(heap_caps_aligned_alloc(16, 65552*2, MALLOC_CAP_8BIT));
    auto* output = static_cast<int16_t*>(heap_caps_aligned_alloc(16, 65552*2, MALLOC_CAP_8BIT));
    alignas(16) int16_t table[2056];
    for (int i = 0; i < 2049; ++i) table[i] = i - 1024;
    for (int i = 0; i < 65536; ++i) input[i] = i - 32768;
    for (int offset : {0,1}) {
        for (int size : {521,65535}) {
            dl::base::lut_s16_nearest_neighbor(output + offset, input + offset, size, table, 32);
            int mismatches = 0;
            for (int i = 0; i < size; ++i) {
                int expected = (i + offset + 16)/32 - 1024;
                mismatches += output[i+offset] != expected;
            }
            printf("MINIMAL {\"event\":\"lut\",\"offset\":%d,\"size\":%d,\"mismatches\":%d}\n",offset,size,mismatches);
        }
    }
    heap_caps_free(input);
    heap_caps_free(output);
}

extern "C" void app_main() {
    convolution(true);
    convolution(false);
    lookup();
    printf("MINIMAL {\"event\":\"complete\"}\n");
    for (;;) vTaskDelay(pdMS_TO_TICKS(1000));
}
