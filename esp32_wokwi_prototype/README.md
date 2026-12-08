# Simulated ESP32 prototype (Wokwi)

Files: `sketch.ino`, `diagram.json`, `wokwi-project.txt` (unchanged from the authors' Wokwi project).

**This is a simulation, not a hardware measurement.** The sketch was executed in the Wokwi ESP32 simulator
(ESP32-WROOM-32 model, 240 MHz dual-core Xtensa LX6). The figures reported in the paper (Table 5) are what the
simulator printed: 659.22 us per four-sensor step, 1,517 observations/s, 0 B heap change, 332,616 B free heap.
Wokwi does not reproduce instruction timing exactly, so treat the latency as indicative.

The sketch is a **simplified prototype**, not the configuration evaluated in the paper:

| Aspect | Sketch | Paper configuration (Section 4) |
|---|---|---|
| Collective / contextual window | W = 16 (shared) | W = 120, L = 15 |
| Temporal scaling | EWMA of abs(dx), alpha = 0.2 | Finch EWMA variance, alpha = 0.01 |
| Welford update | ungated | gated (0.85) after warm-up |
| Slope | O(W) loop over the ring buffer | O(1) window-local shift identity |
| Collective score | (x_t - window mean) / sigma | (window mean - running mean) / sigma |

To run: open https://wokwi.com, create an ESP32 project, paste `sketch.ino` and `diagram.json`, start the simulation and read the serial monitor.
