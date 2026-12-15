#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include "audit_data.h"
#include "dl_model_base.hpp"
#include "esp_task_wdt.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "psa/crypto.h"

extern const uint8_t audit_model[], audit_model_end[];
extern const uint8_t audit_inputs[], audit_inputs_end[];
extern const uint8_t audit_expected[], audit_expected_end[];

static void digest(const uint8_t* data, size_t bytes, char* result) {
    uint8_t hash[32];
    size_t written = 0;
    if (psa_hash_compute(PSA_ALG_SHA_256, data, bytes, hash, 32, &written) != PSA_SUCCESS || written != 32) abort();
    for (int i = 0; i < 32; ++i) snprintf(result + 2*i, 3, "%02x", hash[i]);
}

static int value(const uint8_t* data, int index) {
    return AUDIT_WIDTH == 1 ? reinterpret_cast<const int8_t*>(data)[index] : reinterpret_cast<const int16_t*>(data)[index];
}

extern "C" void app_main() {
    ESP_ERROR_CHECK(esp_task_wdt_add(nullptr));
    if (psa_crypto_init() != PSA_SUCCESS) abort();
    char mh[65], ih[65], eh[65];
    digest(audit_model, audit_model_end - audit_model, mh);
    digest(audit_inputs, audit_inputs_end - audit_inputs, ih);
    digest(audit_expected, audit_expected_end - audit_expected, eh);
    if (strcmp(mh, AUDIT_MODEL_SHA) || strcmp(ih, AUDIT_INPUT_SHA) || strcmp(eh, AUDIT_EXPECTED_SHA)) abort();
    printf("AUDIT {\"event\":\"identity\",\"model\":\"%s\",\"inputs\":\"%s\",\"expected\":\"%s\"}\n",mh,ih,eh);
    dl::Model model(reinterpret_cast<const char*>(audit_model), fbs::MODEL_LOCATION_IN_FLASH_RODATA,
                    128 * 1024, dl::MEMORY_MANAGER_GREEDY, nullptr, false);
    if (!model.is_built() || model.get_input()->get_bytes() != AUDIT_INPUT_BYTES) abort();
    // The serialized graph has exactly 30 modules, verified by desktop preparation.
    for (int sample = 0; sample < 4; ++sample) {
        for (int isolated = 0; isolated < 2; ++isolated) {
            memcpy(model.get_input()->data, audit_inputs + sample * AUDIT_INPUT_BYTES, AUDIT_INPUT_BYTES);
            for (int layer = 0; layer < 30; ++layer) {
                if (isolated && layer) {
                    auto* input = model.get_intermediate(tensor_names[layer-1]);
                    const int bytes = offsets[layer] - offsets[layer-1];
                    if (!input || input->get_bytes() != bytes) abort();
                    memcpy(input->data, audit_expected + sample * AUDIT_SAMPLE_BYTES + offsets[layer-1], bytes);
                }
                model.run(30, layer, dl::RUNTIME_MODE_SINGLE_CORE);
                auto* output = model.get_intermediate(tensor_names[layer]);
                const int bytes = offsets[layer+1] - offsets[layer];
                if (!output || output->get_bytes() != bytes) abort();
                const auto* actual = static_cast<const uint8_t*>(output->data);
                const auto* expected = audit_expected + sample * AUDIT_SAMPLE_BYTES + offsets[layer];
                int count = 0, maximum = 0;
                for (int i = 0; i < bytes / AUDIT_WIDTH; ++i) {
                    int error = abs(value(actual,i) - value(expected,i));
                    count += error != 0;
                    if (error > maximum) maximum = error;
                }
                char hash[65];
                digest(actual, bytes, hash);
                printf("AUDIT {\"event\":\"tensor\",\"sample\":%d,\"isolated\":%d,\"layer\":%d,\"count\":%d,\"max_lsb\":%d,\"sha256\":\"%s\",\"examples\":[",sample,isolated,layer,count,maximum,hash);
                int printed = 0;
                for (int i = 0; i < bytes / AUDIT_WIDTH && printed < 8; ++i) {
                    if (value(actual,i) != value(expected,i)) {
                        printf("%s[%d,%d,%d]",printed ? "," : "",i,value(expected,i),value(actual,i));
                        ++printed;
                    }
                }
                printf("]}\n");
                ESP_ERROR_CHECK(esp_task_wdt_reset());
                vTaskDelay(1);
            }
        }
    }
    printf("AUDIT {\"event\":\"complete\"}\n");
    for (;;) vTaskDelay(pdMS_TO_TICKS(1000));
}
