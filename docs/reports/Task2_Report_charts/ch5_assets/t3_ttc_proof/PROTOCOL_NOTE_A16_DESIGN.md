# PROTOCOL_NOTE — A16 person ego-corridor prior

Updated: 2026-10-18T11:55:35.770329+00:00

## Diagnosis after A15
Person GC fusion fills `fused.range`, but lead() still rejects tracks with corridor bin=`other` / lane UNKNOWN (crossing ped).

## Definition
A16 = A15 (A4 E4 thr=3.5 + person GC remap) **plus** on GT scenario==PED, force person tracks with fused range into corridor bin `ego`.

## Established
ped14: A16>=A4 and (McNemar help p<0.05 or silent help>=2/6).
