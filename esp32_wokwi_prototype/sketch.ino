#include <Arduino.h>
#include <math.h>

#define NUM_SENSORS 4
#define WINDOW_SIZE 16

struct SentraChannelState {
  // Welford Point Channel
  uint32_t count = 0;
  float mean = 0.0f;
  float m2 = 0.0f;

  // Sliding-Window Collective Channel
  float ring_buf[WINDOW_SIZE] = {0.0f};
  uint8_t ring_idx = 0;
  uint8_t ring_count = 0;
  float ring_sum = 0.0f;

  // Temporal EWMA First-Difference Channel
  float prev_val = 0.0f;
  float ewma_diff = 0.0f;
  bool initialized = false;

  // Contextual OLS Slope Channel (x = 0..W-1 constants precomputed)
  float x_mean = (WINDOW_SIZE - 1) * 0.5f;
  float x_var = 0.0f;
};

SentraChannelState state[NUM_SENSORS];
float features[NUM_SENSORS][4];

inline float saturate_g(float z) {
  return tanhf(fabsf(z) / 3.0f);
}

void init_sentra() {
  for (int s = 0; s < NUM_SENSORS; s++) {
    float xv = 0.0f;
    for (int i = 0; i < WINDOW_SIZE; i++) {
      float dx = i - state[s].x_mean;
      xv += dx * dx;
    }
    state[s].x_var = xv;
  }
}

void process_sample(const float raw[NUM_SENSORS]) {
  const float alpha = 0.2f;
  const float eps = 1e-6f;

  for (int s = 0; s < NUM_SENSORS; s++) {
    SentraChannelState &st = state[s];
    float x = raw[s];

    // 1. Causal Feature Extraction (using state up to t-1)
    float std_dev = (st.count > 1) ? sqrtf(st.m2 / (st.count - 1)) : 1.0f;
    float z_p = (st.count > 0) ? (x - st.mean) / (std_dev + eps) : 0.0f;
    features[s][0] = saturate_g(z_p);

    float win_mean = (st.ring_count > 0) ? (st.ring_sum / st.ring_count) : x;
    float z_c = (x - win_mean) / (std_dev + eps);
    features[s][1] = saturate_g(z_c);

    float diff = st.initialized ? (x - st.prev_val) : 0.0f;
    float z_t = diff / (st.ewma_diff + eps);
    features[s][2] = saturate_g(z_t);

    float slope = 0.0f;
    if (st.ring_count == WINDOW_SIZE) {
      float cov_xy = 0.0f;
      for (int i = 0; i < WINDOW_SIZE; i++) {
        uint8_t idx = (st.ring_idx + i) % WINDOW_SIZE;
        cov_xy += (i - st.x_mean) * (st.ring_buf[idx] - win_mean);
      }
      slope = cov_xy / (st.x_var + eps);
    }
    features[s][3] = saturate_g(slope / (std_dev + eps));

    // 2. O(1) Causal State Update (post-extraction)
    st.count++;
    float delta = x - st.mean;
    st.mean += delta / st.count;
    float delta2 = x - st.mean;
    st.m2 += delta * delta2;

    if (st.ring_count == WINDOW_SIZE) {
      st.ring_sum -= st.ring_buf[st.ring_idx];
    } else {
      st.ring_count++;
    }
    st.ring_buf[st.ring_idx] = x;
    st.ring_sum += x;
    st.ring_idx = (st.ring_idx + 1) % WINDOW_SIZE;

    if (st.initialized) {
      st.ewma_diff = alpha * fabsf(diff) + (1.0f - alpha) * st.ewma_diff;
    } else {
      st.initialized = true;
    }
    st.prev_val = x;
  }
}

void setup() {
  Serial.begin(115200);
  delay(1000);
  init_sentra();

  uint32_t heap_before = ESP.getFreeHeap();
  float dummy_sensor[NUM_SENSORS] = {22.4f, 41.2f, 450.0f, 2.65f};

  // Warm-up
  for (int i = 0; i < 100; i++) {
    dummy_sensor[0] += 0.01f;
    process_sample(dummy_sensor);
  }

  // Latency Microbenchmark (10,000 iterations)
  const int N_ITER = 10000;
  uint64_t t_start = esp_timer_get_time();
  for (int i = 0; i < N_ITER; i++) {
    dummy_sensor[0] = 22.0f + (i % 10) * 0.05f;
    process_sample(dummy_sensor);
  }
  uint64_t t_end = esp_timer_get_time();
  uint32_t heap_after = ESP.getFreeHeap();

  double avg_us = (double)(t_end - t_start) / N_ITER;
  double throughput = 1e6 / avg_us;

  Serial.println("=== SENTRA-Stream ESP32 Microbenchmark ===");
  Serial.printf("CPU Frequency : %u MHz\n", getCpuFrequencyMhz());
  Serial.printf("Avg Latency   : %.2f us / reading\n", avg_us);
  Serial.printf("Throughput    : %.0f readings/s\n", throughput);
  Serial.printf("Heap Delta    : %d bytes\n", (int)(heap_before - heap_after));
}

void loop() {
  delay(1000);
}