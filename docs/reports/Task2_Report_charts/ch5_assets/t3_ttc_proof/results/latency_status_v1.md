# Latency status (AFK6)

- yolov10s bench stamp: **NOT_FINAL**
- Reason: GPU clocks not locked (`nvidia-smi` snapshot recorded in JSON).
- DeepOcSort: +74 ms p50 vs baseline → latency DQO fail (cross-link `exp/tracking-p2`).
- Do not promote FINAL numbers until clocks locked on AC power.
