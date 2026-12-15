#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include "bench_data.h"
#include "esp_heap_caps.h"
#include "esp_memory_utils.h"
#include "esp_timer.h"
#include "esp_flash.h"
#include "esp_psram.h"
#include "esp_task_wdt.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "psa/crypto.h"
#ifdef BENCH_ESPDL
#include "dl_model_base.hpp"
#else
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#endif

extern const uint8_t model_data[] asm("stage4_model_start");
extern const uint8_t model_end[] asm("stage4_model_end");
extern const uint8_t input_data[] asm("stage4_inputs_start");
extern const uint8_t input_end[] asm("stage4_inputs_end");

static void memory(const char* stage) {
    printf("BENCH {\"event\":\"memory\",\"stage\":\"%s\",\"internal_free\":%u,\"internal_largest\":%u,\"internal_min\":%u,\"psram_free\":%u,\"psram_min\":%u}\n", stage,
        unsigned(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)),
        unsigned(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)),
        unsigned(heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)),
        unsigned(heap_caps_get_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)),
        unsigned(heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)));
}

static void digest(const uint8_t* data, size_t bytes, char* result) {
    uint8_t hash[32];
    size_t written = 0;
    if (psa_hash_compute(PSA_ALG_SHA_256, data, bytes, hash, sizeof(hash), &written) != PSA_SUCCESS || written != 32) abort();
    for (int i = 0; i < 32; ++i) snprintf(result + 2*i, 3, "%02x", hash[i]);
}

extern "C" void app_main() {
    ESP_ERROR_CHECK(esp_task_wdt_add(nullptr));
    if (psa_crypto_init() != PSA_SUCCESS) abort();
    char model_hash[65], input_hash[65];
    digest(model_data, model_end - model_data, model_hash);
    digest(input_data, input_end - input_data, input_hash);
    if (strcmp(model_hash, BENCH_MODEL_SHA) || strcmp(input_hash, BENCH_INPUT_SHA)) abort();
    uint32_t flash_size = 0;
    ESP_ERROR_CHECK(esp_flash_get_size(nullptr, &flash_size));
    printf("BENCH {\"event\":\"start\",\"name\":\"%s\",\"model_sha256\":\"%s\",\"inputs_sha256\":\"%s\",\"flash_bytes\":%u,\"psram_bytes\":%u,\"cpu_mhz\":%d}\n",
           BENCH_NAME, model_hash, input_hash, unsigned(flash_size), unsigned(esp_psram_get_size()), CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    memory("baseline");
    const int64_t init_start = esp_timer_get_time();
    void* input;
    void* output;
    int input_bytes, output_bytes;
#ifdef BENCH_ESPDL
    // Reserve 128 KiB internal activations; keep original full-size parameters in Flash.
    dl::Model model(reinterpret_cast<const char*>(model_data), fbs::MODEL_LOCATION_IN_FLASH_RODATA,
                    128 * 1024, dl::MEMORY_MANAGER_GREEDY, nullptr, false);
    if (!model.is_built()) abort();
    auto* source = model.get_input();
    auto* target = model.get_output();
    if ((source->dtype != dl::DATA_TYPE_INT8 && source->dtype != dl::DATA_TYPE_INT16) ||
        (target->dtype != dl::DATA_TYPE_INT8 && target->dtype != dl::DATA_TYPE_INT16)) abort();
    input = source->data;
    output = target->data;
    input_bytes = source->get_bytes();
    output_bytes = target->get_bytes();
    const int64_t init_us = esp_timer_get_time() - init_start;
    printf("BENCH {\"event\":\"allocated\",\"init_us\":%lld,\"input_exponent\":%d,\"output_exponent\":%d,\"input_width\":%u,\"output_width\":%u}\n",
        init_us, source->get_exponent(), target->get_exponent(), unsigned(source->get_dtype_bytes()), unsigned(target->get_dtype_bytes()));
    auto invoke = [&model]() { model.run(dl::RUNTIME_MODE_SINGLE_CORE); };
#else
    constexpr size_t arena_bytes = 128 * 1024;
    auto* arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, arena_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    if (!arena) abort();
    tflite::MicroMutableOpResolver<6> resolver;
    for (auto status : {resolver.AddConv2D(), resolver.AddDepthwiseConv2D(), resolver.AddMean(),
                        resolver.AddFullyConnected(), resolver.AddReshape(), resolver.AddRelu()}) {
        if (status != kTfLiteOk) abort();
    }
    tflite::MicroInterpreter model(tflite::GetModel(model_data), resolver, arena, arena_bytes);
    if (model.AllocateTensors() != kTfLiteOk) abort();
    auto* source = model.input(0);
    auto* target = model.output(0);
    if ((source->type != kTfLiteInt8 && source->type != kTfLiteInt16) ||
        (target->type != kTfLiteInt8 && target->type != kTfLiteInt16)) abort();
    input = source->data.raw;
    output = target->data.raw;
    input_bytes = source->bytes;
    output_bytes = target->bytes;
    const int64_t init_us = esp_timer_get_time() - init_start;
    printf("BENCH {\"event\":\"allocated\",\"init_us\":%lld,\"arena_used\":%u,\"arena_reserved\":%u,\"arena_external\":%s}\n",
        init_us, unsigned(model.arena_used_bytes()), unsigned(arena_bytes), esp_ptr_external_ram(arena) ? "true" : "false");
    auto invoke = [&model]() { if (model.Invoke() != kTfLiteOk) abort(); };
#endif
    if (input_bytes != BENCH_INPUT_BYTES || output_bytes != BENCH_OUTPUT_BYTES ||
        input_end - input_data != BENCH_SAMPLES * BENCH_INPUT_BYTES) abort();
    printf("BENCH {\"event\":\"buffers\",\"input_bytes\":%d,\"output_bytes\":%d,\"input_external\":%s,\"output_external\":%s}\n",
        input_bytes, output_bytes, esp_ptr_external_ram(input) ? "true" : "false", esp_ptr_external_ram(output) ? "true" : "false");
    memory("initialized");
    for (int sample = 0; sample < BENCH_SAMPLES; ++sample) {
        for (int repeat = -BENCH_WARMUPS; repeat < BENCH_ITERATIONS; ++repeat) {
            const auto* pristine = input_data + sample * input_bytes;
            memcpy(input, pristine, input_bytes);
            if (memcmp(input, pristine, input_bytes)) abort();
            const int64_t begin = esp_timer_get_time();
            invoke();
            const int64_t elapsed = esp_timer_get_time() - begin;
            if (repeat >= 0) {
                printf("BENCH {\"event\":\"invoke\",\"sample\":%d,\"repeat\":%d,\"us\":%lld,\"refilled\":true,\"output\":[", sample, repeat, elapsed);
                for (int i = 0; i < output_bytes / BENCH_OUTPUT_WIDTH; ++i) {
                    const int value = BENCH_OUTPUT_WIDTH == 1 ? static_cast<int8_t*>(output)[i] : static_cast<int16_t*>(output)[i];
                    printf("%s%d", i ? "," : "", value);
                }
                printf("]}\n");
            }
            ESP_ERROR_CHECK(esp_task_wdt_reset());
            vTaskDelay(1);
        }
    }
    memory("complete");
    // One additional diagnostic pass per boot, excluded from timed distributions.
    memcpy(input, input_data, input_bytes);
    if (memcmp(input, input_data, input_bytes)) abort();
    const auto profile = model.get_module_info();
    for (const auto& item : profile) {
        printf("BENCH {\"event\":\"profile\",\"name\":\"%s\",\"type\":\"%s\",\"latency\":%u}\n",
            item.first.c_str(), item.second.type.c_str(), unsigned(item.second.latency));
    }
    ESP_ERROR_CHECK(esp_task_wdt_reset());
    printf("BENCH {\"event\":\"complete\",\"samples\":%d,\"iterations\":%d}\n", BENCH_SAMPLES, BENCH_ITERATIONS);
    for (;;) vTaskDelay(pdMS_TO_TICKS(1000));
}
