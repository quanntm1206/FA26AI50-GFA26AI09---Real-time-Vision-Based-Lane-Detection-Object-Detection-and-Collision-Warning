# PROTOCOL_NOTE — A17 hybrid scale+kinematic ped

Updated: 2026-10-18T11:57:56.433958+00:00

## Diagnosis
A16 selects person lead after GC fusion + ego bin, but E4 scale-TTC stays None (intermittent bbox / sdot). Need kinematic TTC = fused_range/ego_gt with late-suppress (>=1.2s).

## Definition
A17 = A16 lead path OR kinematic warn (range/ego < thr AND ttc>=1.2), debounce shared.

## Established
ped14 A17>=A4 and (McNemar help p<0.05 or silent help>=2/6).
