#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "esp_rom_crc.h"
#include "driver/uart.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_dsp.h"
#include "fixture.h"

static float *normalized, *patch;
static float *window_dump, *fft_dump, *magnitude_dump, *mel_dump;
static float fft_buffer[1024] __attribute__((aligned(16)));
static float magnitude[257];
static int64_t stages[6];

static void memory(const char *tag) {
    printf("MEM {\"tag\":\"%s\",\"internal_free\":%u,\"internal_min\":%u,\"internal_largest\":%u,\"psram_free\":%u,\"psram_min\":%u,\"psram_largest\":%u,\"stack_high_water_bytes\":%u}\n",tag,
        heap_caps_get_free_size(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT),heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT),heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT),
        heap_caps_get_free_size(MALLOC_CAP_SPIRAM),heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM),heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM),(unsigned)uxTaskGetStackHighWaterMark(NULL));
}
static void *allocate(size_t n, uint32_t caps) {
    void *p=heap_caps_malloc(n,caps); assert(p); return p;
}
static void compute(int input, int profile, int diagnostic) {
    int64_t t=0;
    if(profile) memset(stages,0,sizeof(stages));
    if(profile) t=esp_timer_get_time();
    for(int i=0;i<15600;i++) normalized[i]=pcm_inputs[input*15600+i]*(1.0f/32768.0f);
    if(profile) stages[0]+=esp_timer_get_time()-t;
    for(int frame=0;frame<96;frame++) {
        if(profile) t=esp_timer_get_time();
        for(int i=0;i<512;i++) { fft_buffer[2*i]=i<400?normalized[frame*160+i]*hann[i]:0; fft_buffer[2*i+1]=0; }
        if(profile) stages[1]+=esp_timer_get_time()-t;
        if(diagnostic) for(int i=0;i<400;i++) window_dump[frame*400+i]=fft_buffer[2*i];
        if(profile) t=esp_timer_get_time();
        ESP_ERROR_CHECK(dsps_fft2r_fc32(fft_buffer,512));
        ESP_ERROR_CHECK(dsps_bit_rev_fc32(fft_buffer,512));
        if(profile) stages[2]+=esp_timer_get_time()-t;
        if(diagnostic) memcpy(fft_dump+frame*514,fft_buffer,514*sizeof(float));
        if(profile) t=esp_timer_get_time();
        for(int k=0;k<257;k++) magnitude[k]=sqrtf(fft_buffer[2*k]*fft_buffer[2*k]+fft_buffer[2*k+1]*fft_buffer[2*k+1]);
        if(profile) stages[3]+=esp_timer_get_time()-t;
        if(diagnostic) memcpy(magnitude_dump+frame*257,magnitude,257*sizeof(float));
        if(profile) t=esp_timer_get_time();
        for(int m=0;m<64;m++) {
            float sum=0;
            for(int j=mel_offsets[m];j<mel_offsets[m+1];j++) sum+=magnitude[mel_bins[j]]*mel_values[j];
            patch[frame*64+m]=sum;
        }
        if(profile) stages[4]+=esp_timer_get_time()-t;
        if(diagnostic) memcpy(mel_dump+frame*64,patch+frame*64,64*sizeof(float));
        if(profile) t=esp_timer_get_time();
        for(int m=0;m<64;m++) patch[frame*64+m]=logf(patch[frame*64+m]+.001f);
        if(profile) stages[5]+=esp_timer_get_time()-t;
    }
}
static void dump(int input,const char *name,const float *p,int n) {
    for(int i=0;i<n;i++) assert(isfinite(p[i]));
    printf("ARRAY %d %s %d\n",input,name,n*4); fflush(stdout);
    ESP_ERROR_CHECK(uart_wait_tx_done(UART_NUM_0,pdMS_TO_TICKS(10000)));
    assert(uart_write_bytes(UART_NUM_0,p,n*4)==n*4);
    ESP_ERROR_CHECK(uart_wait_tx_done(UART_NUM_0,pdMS_TO_TICKS(30000)));
    printf("\n");
}
void app_main(void) {
    setvbuf(stdout,NULL,_IONBF,0);
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0,2048,0,0,NULL,0));
    ESP_ERROR_CHECK(uart_set_baudrate(UART_NUM_0,921600));
    printf("READY stage8 inputs=%d reset=%d\n",INPUT_COUNT,esp_reset_reason());
    uint8_t mode=0;
    while(uart_read_bytes(UART_NUM_0,&mode,1,pdMS_TO_TICKS(1000))!=1 || (mode!='D' && mode!='B')) vTaskDelay(1);
    memory("before_init");
    int64_t start=esp_timer_get_time();
    normalized=allocate(15600*4,MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
    patch=allocate(6144*4,MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
    ESP_ERROR_CHECK(dsps_fft2r_init_fc32(NULL,512));
    printf("INIT %lld\n",(long long)(esp_timer_get_time()-start));
    memory("after_init");
    for(int input=0;input<INPUT_COUNT;input++) {
        compute(input,0,0);
        for(int run=0;run<10;run++) {
            start=esp_timer_get_time(); compute(input,0,0); int64_t elapsed=esp_timer_get_time()-start;
            for(int i=0;i<6144;i++) assert(isfinite(patch[i]));
            uint32_t crc=esp_rom_crc32_le(0,(const uint8_t *)patch,6144*4);
            printf("TIME {\"input\":%d,\"run\":%d,\"us\":%lld,\"crc32\":%u}\n",input,run,(long long)elapsed,(unsigned)crc);
            vTaskDelay(1);
        }
        compute(input,1,0);
        printf("PROFILE {\"input\":%d,\"us\":[%lld,%lld,%lld,%lld,%lld,%lld]}\n",input,(long long)stages[0],(long long)stages[1],(long long)stages[2],(long long)stages[3],(long long)stages[4],(long long)stages[5]);
    }
    memory("benchmark_peak");
    assert(heap_caps_check_integrity_all(true));
    if(mode=='D') {
        window_dump=allocate(96*400*4,MALLOC_CAP_SPIRAM);
        fft_dump=allocate(96*514*4,MALLOC_CAP_SPIRAM);
        magnitude_dump=allocate(96*257*4,MALLOC_CAP_SPIRAM);
        mel_dump=allocate(6144*4,MALLOC_CAP_SPIRAM);
        for(int input=0;input<INPUT_COUNT;input++) {
            compute(input,0,1);
            dump(input,"normalization",normalized,15600);
            dump(input,"windowing",window_dump,96*400);
            dump(input,"fft",fft_dump,96*514);
            dump(input,"magnitude",magnitude_dump,96*257);
            dump(input,"mel",mel_dump,6144);
            dump(input,"logmel",patch,6144);
            vTaskDelay(1);
        }
        memory("diagnostic_peak");
    }
    assert(heap_caps_check_integrity_all(true));
    printf("DONE stage8\n");
}
