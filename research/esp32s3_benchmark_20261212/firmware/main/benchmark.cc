#include <cstdio>
#include <cstring>
#include <cstdint>
#include "bench_data.h"
#include "esp_heap_caps.h"
#include "esp_psram.h"
#include "esp_timer.h"
#include "esp_system.h"
#include "esp_flash.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

extern const uint8_t model_data[] asm("_binary_model_tflite_start");
extern const uint8_t model_end[] asm("_binary_model_tflite_end");
extern const uint8_t input_data[] asm("_binary_inputs_bin_start");
extern const uint8_t input_end[] asm("_binary_inputs_bin_end");
#ifndef BENCH_ARENA_BYTES
#define BENCH_ARENA_BYTES (6 * 1024 * 1024)
#endif
#ifndef BENCH_ARENA_INTERNAL
#define BENCH_ARENA_INTERNAL 0
#endif

static constexpr uint32_t internal_caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
static constexpr uint32_t external_caps = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;

static void memory(const char* stage) {
    printf("BENCH {\"event\":\"memory\",\"stage\":\"%s\","
           "\"internal_total\":%u,\"internal_free\":%u,\"internal_min_free\":%u,\"internal_largest\":%u,"
           "\"psram_total\":%u,\"psram_free\":%u,\"psram_min_free\":%u,\"psram_largest\":%u,"
           "\"stack_min_free_bytes\":%u}\n", stage,
           unsigned(heap_caps_get_total_size(internal_caps)),
           unsigned(heap_caps_get_free_size(internal_caps)),
           unsigned(heap_caps_get_minimum_free_size(internal_caps)),
           unsigned(heap_caps_get_largest_free_block(internal_caps)),
           unsigned(heap_caps_get_total_size(external_caps)),
           unsigned(heap_caps_get_free_size(external_caps)),
           unsigned(heap_caps_get_minimum_free_size(external_caps)),
           unsigned(heap_caps_get_largest_free_block(external_caps)),
           unsigned(uxTaskGetStackHighWaterMark(nullptr)));
}

extern "C" void app_main() {
    // Start local heap low-water monitoring before interpreter construction.
    ESP_ERROR_CHECK(heap_caps_monitor_local_minimum_free_size_start());
    uint32_t flash_bytes = 0;
    ESP_ERROR_CHECK(esp_flash_get_size(nullptr, &flash_bytes));
    printf("BENCH {\"event\":\"start\",\"model\":\"%s\",\"model_sha256\":\"%s\","
           "\"inputs_sha256\":\"%s\",\"idf\":\"%s\",\"psram_total\":%u,"
           "\"flash_total\":%u,\"model_bytes\":%u,\"arena_capacity\":%u,\"arena_internal\":%d}\n",
           BENCH_NAME, BENCH_MODEL_SHA, BENCH_INPUT_SHA, esp_get_idf_version(),
           unsigned(esp_psram_get_size()), unsigned(flash_bytes), unsigned(model_end-model_data),
           unsigned(BENCH_ARENA_BYTES), BENCH_ARENA_INTERNAL);
    memory("baseline");
    if (flash_bytes != 16*1024*1024 || esp_psram_get_size() != 8*1024*1024) {
        printf("BENCH {\"event\":\"failure\",\"stage\":\"platform_capacity\"}\n");
        return;
    }
    auto* arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, BENCH_ARENA_BYTES,
                                       BENCH_ARENA_INTERNAL ? internal_caps : external_caps));
    if (!arena) {
        printf("BENCH {\"event\":\"failure\",\"stage\":\"arena_alloc\"}\n");
        memory("failed");
        return;
    }
    const auto* model = tflite::GetModel(model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        printf("BENCH {\"event\":\"failure\",\"stage\":\"schema\"}\n");
        return;
    }
    tflite::MicroMutableOpResolver<10> resolver;
    TfLiteStatus registrations[] = {resolver.AddReshape(), resolver.AddConv2D(),
        resolver.AddDepthwiseConv2D(), resolver.AddMean(), resolver.AddFullyConnected(),
        resolver.AddLogistic(), resolver.AddDequantize(), resolver.AddShape(),
        resolver.AddStridedSlice(), resolver.AddPack()};
    for (auto status : registrations) {
        if (status != kTfLiteOk) {
            printf("BENCH {\"event\":\"failure\",\"stage\":\"resolver\"}\n");
            return;
        }
    }
    tflite::MicroInterpreter interpreter(model, resolver, arena, BENCH_ARENA_BYTES);
    if (interpreter.AllocateTensors() != kTfLiteOk) {
        printf("BENCH {\"event\":\"failure\",\"stage\":\"AllocateTensors\"}\n");
        memory("failed");
        return;
    }
    auto* input = interpreter.input(0);
    auto* output = interpreter.output(0);
    printf("BENCH {\"event\":\"allocated\",\"arena_used\":%u,\"input_type\":%d,\"output_type\":%d}\n",
           unsigned(interpreter.arena_used_bytes()), input->type, output->type);
    if (input->bytes != BENCH_INPUT_BYTES || output->bytes != BENCH_OUTPUT_BYTES ||
        input_end-input_data != BENCH_INPUT_BYTES*BENCH_SAMPLES) {
        printf("BENCH {\"event\":\"failure\",\"stage\":\"tensor_size\"}\n");
        return;
    }
    memory("allocated");
    for (int sample=0; sample<BENCH_SAMPLES; ++sample) {
        memcpy(input->data.raw, input_data+sample*BENCH_INPUT_BYTES, BENCH_INPUT_BYTES);
        // One warm-up per sample precedes the timed calls.
        if (interpreter.Invoke() != kTfLiteOk) {
            printf("BENCH {\"event\":\"failure\",\"stage\":\"Invoke\",\"sample\":%d}\n", sample);
            memory("failed");
            return;
        }
        for (int iteration=0; iteration<10; ++iteration) {
            const int64_t begin = esp_timer_get_time();
            const auto status = interpreter.Invoke();
            const int64_t elapsed = esp_timer_get_time()-begin;
            printf("BENCH {\"event\":\"invoke\",\"sample\":%d,\"iteration\":%d,\"us\":%lld,\"ok\":%s}\n",
                   sample, iteration, static_cast<long long>(elapsed), status == kTfLiteOk ? "true" : "false");
            if (status != kTfLiteOk) return;
        }
        // Raw little-endian tensor bytes allow independent desktop comparison.
        printf("BENCH {\"event\":\"output\",\"sample\":%d,\"hex\":\"", sample);
        const auto* bytes = reinterpret_cast<const uint8_t*>(output->data.raw);
        for (size_t i=0; i<output->bytes; ++i) printf("%02x", bytes[i]);
        printf("\"}\n");
        memory("invoked");
    }
    memory("complete");
    ESP_ERROR_CHECK(heap_caps_monitor_local_minimum_free_size_stop());
    printf("BENCH {\"event\":\"complete\",\"samples\":%d}\n", BENCH_SAMPLES);
}
