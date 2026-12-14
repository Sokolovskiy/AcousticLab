#include <cstdio>
#include <cstring>
#include <cstdint>
#include "bench_data.h"
#include "esp_heap_caps.h"
#include "esp_memory_utils.h"
#include "esp_timer.h"
#include "esp_task_wdt.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

extern const uint8_t model_data[] asm("_binary_model_tflite_start");
extern const uint8_t input_data[] asm("_binary_inputs_bin_start");
#ifndef BENCH_RELOAD_INPUT
#define BENCH_RELOAD_INPUT 1
#endif
#ifndef BENCH_ARENA_INTERNAL
#define BENCH_ARENA_INTERNAL 0
#endif
static int current_node;
struct Record { int64_t us; uint32_t hash; int tensor; int bytes; int type; int16_t head[8]; };
static Record records[64];
static TfLiteStatus (*original[256])(TfLiteContext*, TfLiteNode*);
static uint8_t* snapshot;
static int snapshot_bytes;

static uint32_t input_hash(tflite::MicroInterpreter& interpreter, unsigned count) {
    uint32_t hash = 2166136261u;
    for (unsigned i = 0; i < count; ++i) {
        auto* tensor = interpreter.input(i);
        const auto* data = reinterpret_cast<const uint8_t*>(tensor->data.raw);
        for (size_t j = 0; j < tensor->bytes; ++j) hash = (hash ^ data[j]) * 16777619u;
    }
    return hash;
}

static TfLiteStatus traced_invoke(TfLiteContext* context, TfLiteNode* node) {
    const int index = current_node++;
    if (index >= 64) return kTfLiteError;
    const auto* model = tflite::GetModel(model_data);
    const auto* op = model->subgraphs()->Get(0)->operators()->Get(index);
    const int code = model->operator_codes()->Get(op->opcode_index())->builtin_code();
    const int64_t begin = esp_timer_get_time();
    const auto status = original[code](context, node);
    records[index].us = esp_timer_get_time() - begin;
    if (status != kTfLiteOk) return status;
    const auto* out = tflite::micro::GetEvalOutput(context, node, 0);
    const int width = out->type == kTfLiteInt32 ? 4 : out->type == kTfLiteInt16 ? 2 : 1;
    const int bytes = tflite::micro::GetTensorShape(out).FlatSize() * width;
    const auto* data = reinterpret_cast<const uint8_t*>(out->data.raw);
    uint32_t hash = 2166136261u;
    for (int i = 0; i < bytes; ++i) hash = (hash ^ data[i]) * 16777619u;
    auto& record = records[index];
    record.hash = hash; record.tensor = node->outputs->data[0]; record.bytes = bytes; record.type = out->type;
    memcpy(record.head, data, bytes < 16 ? bytes : 16);
    if (index == BENCH_SNAPSHOT_NODE && bytes <= 196608) {
        memcpy(snapshot, data, bytes); snapshot_bytes = bytes;
    }
    return status;
}

static void memory(const char* stage) {
    printf("BENCH {\"event\":\"memory\",\"stage\":\"%s\",\"internal_free\":%u,\"internal_largest\":%u,\"internal_min\":%u,\"psram_free\":%u,\"psram_min\":%u}\n", stage,
        unsigned(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)),
        unsigned(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)),
        unsigned(heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)),
        unsigned(heap_caps_get_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)),
        unsigned(heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)));
}

extern "C" void app_main() {
    ESP_ERROR_CHECK(esp_task_wdt_add(nullptr));
    printf("BENCH {\"event\":\"start\",\"model_sha256\":\"%s\",\"inputs_sha256\":\"%s\"}\n", BENCH_MODEL_SHA, BENCH_INPUT_SHA);
    memory("baseline");
    if (BENCH_SNAPSHOT_NODE >= 0) snapshot = static_cast<uint8_t*>(heap_caps_malloc(196608, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (BENCH_SNAPSHOT_NODE >= 0 && !snapshot) abort();
    const uint32_t arena_caps = (BENCH_ARENA_INTERNAL ? MALLOC_CAP_INTERNAL : MALLOC_CAP_SPIRAM) | MALLOC_CAP_8BIT;
    auto* arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, BENCH_ARENA_BYTES, arena_caps));
    if (!arena) { printf("BENCH {\"event\":\"failure\",\"stage\":\"arena\"}\n"); return; }
    tflite::MicroMutableOpResolver<10> resolver;
    TfLiteStatus statuses[] = {resolver.AddShape(), resolver.AddStridedSlice(), resolver.AddPack(), resolver.AddReshape(),
        resolver.AddConv2D(), resolver.AddDepthwiseConv2D(), resolver.AddMean(), resolver.AddFullyConnected(), resolver.AddLogistic(), resolver.AddDequantize()};
    for (auto status : statuses) { if (status != kTfLiteOk) abort(); }
    const auto* model = tflite::GetModel(model_data);
    for (unsigned i = 0; i < model->operator_codes()->size(); ++i) {
        const auto code = model->operator_codes()->Get(i)->builtin_code();
        auto* registration = const_cast<TFLMRegistration*>(resolver.FindOp(code));
        if (!registration || int(code) >= 256) abort();
        original[code] = registration->invoke; registration->invoke = traced_invoke;
    }
    tflite::MicroInterpreter interpreter(model, resolver, arena, BENCH_ARENA_BYTES);
    if (interpreter.AllocateTensors() != kTfLiteOk) { printf("BENCH {\"event\":\"failure\",\"stage\":\"allocate\"}\n"); return; }
    auto* input = interpreter.input(0);
    auto* output = interpreter.output(0);
    printf("BENCH {\"event\":\"allocated\",\"used\":%u,\"reserved\":%u,\"arena_external\":%s,\"input_bytes\":%u,\"output_bytes\":%u}\n", unsigned(interpreter.arena_used_bytes()), unsigned(BENCH_ARENA_BYTES), esp_ptr_external_ram(arena) ? "true" : "false", unsigned(input->bytes), unsigned(output->bytes));
    size_t input_bytes = 0;
    for (unsigned i = 0; i < model->subgraphs()->Get(0)->inputs()->size(); ++i) input_bytes += interpreter.input(i)->bytes;
    if (input_bytes != BENCH_INPUT_BYTES || output->bytes != BENCH_OUTPUT_BYTES) abort();
    memory("allocated");
    for (int sample = 0; sample < BENCH_SAMPLES; ++sample) {
        for (int repeat = 0; repeat < BENCH_ITERATIONS; ++repeat) {
            size_t offset = sample * BENCH_INPUT_BYTES;
            for (unsigned i = 0; i < model->subgraphs()->Get(0)->inputs()->size(); ++i) {
                auto* tensor = interpreter.input(i);
                if (repeat == 0 || BENCH_RELOAD_INPUT) memcpy(tensor->data.raw, input_data + offset, tensor->bytes);
                offset += tensor->bytes;
            }
            const auto before_hash = input_hash(interpreter, model->subgraphs()->Get(0)->inputs()->size());
            current_node = 0; snapshot_bytes = 0;
            const int64_t begin = esp_timer_get_time();
            const auto status = interpreter.Invoke();
            const int64_t elapsed = esp_timer_get_time() - begin;
            const auto after_hash = input_hash(interpreter, model->subgraphs()->Get(0)->inputs()->size());
            ESP_ERROR_CHECK(esp_task_wdt_reset()); vTaskDelay(1);
            printf("BENCH {\"event\":\"invoke\",\"sample\":%d,\"repeat\":%d,\"us\":%lld,\"ok\":%s}\n", sample, repeat, static_cast<long long>(elapsed), status == kTfLiteOk ? "true" : "false");
            printf("BENCH {\"event\":\"input_hash\",\"sample\":%d,\"repeat\":%d,\"before\":%u,\"after\":%u,\"reload\":%d}\n", sample, repeat, unsigned(before_hash), unsigned(after_hash), BENCH_RELOAD_INPUT);
            if (status != kTfLiteOk) return;
            for (int i = 0; i < current_node; ++i) {
                const auto& r = records[i];
                printf("BENCH {\"event\":\"node\",\"sample\":%d,\"repeat\":%d,\"node\":%d,\"tensor\":%d,\"us\":%lld,\"hash\":%u,\"bytes\":%d,\"type\":%d,\"head\":[", sample, repeat, i, r.tensor, static_cast<long long>(r.us), unsigned(r.hash), r.bytes, r.type);
                for (int k = 0; k < 8; ++k) printf("%s%d", k ? "," : "", int(r.head[k]));
                printf("]}\n");
            }
            printf("BENCH {\"event\":\"output\",\"sample\":%d,\"repeat\":%d,\"hex\":\"", sample, repeat);
            for (size_t i = 0; i < output->bytes; ++i) printf("%02x", reinterpret_cast<uint8_t*>(output->data.raw)[i]);
            printf("\"}\n");
            if (snapshot_bytes) {
                printf("BENCH {\"event\":\"snapshot\",\"sample\":%d,\"repeat\":%d,\"node\":%d,\"hex\":\"", sample, repeat, BENCH_SNAPSHOT_NODE);
                for (int i = 0; i < snapshot_bytes; ++i) printf("%02x", snapshot[i]);
                printf("\"}\n");
            }
            ESP_ERROR_CHECK(esp_task_wdt_reset()); vTaskDelay(1);
        }
        memory("sample_complete");
    }
    memory("complete");
    printf("BENCH {\"event\":\"complete\",\"samples\":%d}\n", BENCH_SAMPLES);
    ESP_ERROR_CHECK(esp_task_wdt_delete(nullptr));
}
