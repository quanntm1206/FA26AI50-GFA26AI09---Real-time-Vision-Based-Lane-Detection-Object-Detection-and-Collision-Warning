# Latency operational note

Updated: 2026-10-18T12:20:37.405419+00:00

- **FINAL** still HARD_BLOCKED without admin `nvidia-smi -lgc` (see LATENCY_ADMIN_SOP.md).
- **OPERATIONAL_NOT_FINAL** recorded from Heavy48 bench (p50=10.137 ms) + live nvidia-smi snapshot without clock lock.
- Do not promote OPERATIONAL numbers as protocol FINAL.
