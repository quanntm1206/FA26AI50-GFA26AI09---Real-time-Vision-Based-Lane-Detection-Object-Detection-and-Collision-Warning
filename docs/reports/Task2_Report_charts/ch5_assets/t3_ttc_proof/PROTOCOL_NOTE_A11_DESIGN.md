# PROTOCOL_NOTE — A11 design (RIE v2)

Updated: 2026-10-18T11:27:47.570609+00:00

## Status
Exploratory. Not in locked protocol. Do not retune A4/A8/A10.

## Definition
ground_contact decrease over 3 samples; PED phase==cross; debounce=3

## Selection
ped_dev thr grid {3.5, 4.5, 5.0}; max avoided then net help vs A4 then lower thr. One holdout ped14.

## Established
A_rate >= A4_rate AND (McNemar help p<0.05 OR silent help >=2/6).
