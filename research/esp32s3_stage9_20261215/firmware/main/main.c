#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "driver/i2s_std.h"
#include "driver/uart.h"
#include "esp_check.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"

static volatile uint32_t overflows;
static bool overflow_callback(i2s_chan_handle_t handle, i2s_event_data_t *event, void *context)
{
    (void)handle; (void)event; (void)context;
    overflows++;
    return false;
}

/* Wire header: magic, sequence, frames, queue overflows, read errors,
 * elapsed microseconds, stop reason; then stereo LE32 payload and CRC32.
 * CRC covers header and payload. A zero-frame packet terminates a session.
 */
static void packet(uint32_t sequence, uint32_t frames, uint32_t errors,
                   uint32_t elapsed, uint32_t reason, const void *data)
{
    uint32_t header[] = {0x394d5049, sequence, frames, overflows, errors, elapsed, reason};
    uint32_t crc = esp_rom_crc32_le(0, (const uint8_t *)header, sizeof(header));
    if (frames) crc = esp_rom_crc32_le(crc, data, frames * 8);
    uart_write_bytes(UART_NUM_0, header, sizeof(header));
    if (frames) uart_write_bytes(UART_NUM_0, data, frames * 8);
    uart_write_bytes(UART_NUM_0, &crc, sizeof(crc));
}

void app_main(void)
{
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0, 2048, 0, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_set_baudrate(UART_NUM_0, 2000000));
    i2s_chan_handle_t rx;
    i2s_chan_config_t channel = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    channel.dma_desc_num = 32;
    channel.dma_frame_num = 256;
    ESP_ERROR_CHECK(i2s_new_channel(&channel, NULL, &rx));
    i2s_std_config_t config = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(16000),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO),
        .gpio_cfg = {.mclk = I2S_GPIO_UNUSED, .bclk = GPIO_NUM_4,
                     .ws = GPIO_NUM_5, .dout = I2S_GPIO_UNUSED, .din = GPIO_NUM_6},
    };
    config.slot_cfg.slot_bit_width = I2S_SLOT_BIT_WIDTH_32BIT;
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx, &config));
    i2s_event_callbacks_t callbacks = {.on_recv_q_ovf = overflow_callback};
    ESP_ERROR_CHECK(i2s_channel_register_event_callback(rx, &callbacks, NULL));
    int32_t samples[512];
    for (;;) {
        char line[64];
        size_t length = 0;
        while (length < sizeof(line)-1) {
            uint8_t byte;
            if (uart_read_bytes(UART_NUM_0, &byte, 1, pdMS_TO_TICKS(100)) != 1) continue;
            if (byte == '\n') break;
            line[length++] = (char)byte;
        }
        line[length] = 0;
        unsigned long requested = 0;
        if (sscanf(line, "START %lu", &requested) != 1 || requested < 1 || requested > 9600000) continue;
        overflows = 0;
        uint32_t sequence = 0, total = 0, errors = 0, reason = 0;
        ESP_ERROR_CHECK(i2s_channel_enable(rx));
        /* Allow microphone startup; discard startup data, outside the recording. */
        for (int i = 0; i < 16; i++) {
            size_t bytes;
            ESP_ERROR_CHECK(i2s_channel_read(rx, samples, sizeof(samples), &bytes, 1000));
        }
        int64_t start = esp_timer_get_time();
        while (total < requested) {
            uint8_t stop;
            if (uart_read_bytes(UART_NUM_0, &stop, 1, 0) == 1 && stop == 'S') { reason = 1; break; }
            size_t bytes = 0;
            size_t frames = requested-total < 256 ? requested-total : 256;
            esp_err_t result = i2s_channel_read(rx, samples, frames*8, &bytes, 1000);
            if (result != ESP_OK || bytes != frames*8) { errors++; reason = 2; break; }
            packet(sequence++, frames, errors, (uint32_t)(esp_timer_get_time()-start), 0, samples);
            total += frames;
        }
        ESP_ERROR_CHECK(i2s_channel_disable(rx));
        packet(sequence, 0, errors, (uint32_t)(esp_timer_get_time()-start), reason, NULL);
    }
}
