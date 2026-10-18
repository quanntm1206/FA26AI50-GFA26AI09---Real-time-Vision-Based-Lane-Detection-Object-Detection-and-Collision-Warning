# PROTOCOL_NOTE_A21_DESIGN

Updated: 2026-10-18T13:05:21.784281+00:00

## Question
Can offline size-prior ranging recover ped episodes where track_frames detect person but track_range_risk drops them (ep004), without hurting A20?

## Mechanism
- Observed drop: ep004 has 25 person dets, 0 person risk rows.
- Size prior: Z = fx * H_person / bbox_h (H=1.7m, fx=640 from pack camera).
- **v1 negative:** per-frame inject fired on early frames of non-drop eps → hurt_vs_A20=4.
- **v2:** inject only if episode has zero person-risk rows; else identical to A20.

## Freeze
thr=3.5, debounce=1, min_ttc=2.2, inject=episode_drop_only. Non-PED → A4.

## Holdout ped14 + sandwich
- A21=0.714 vs A20=0.643 vs A4=0.571
- help_vs_A20=1 (ep004), hurt_vs_A20=0; help_vs_A4=2, hurt_vs_A4=0
- highway/FA identity to A4
- established_deployable=True

## Strength
**Moderate** for deployable stack vs A20 (one additional silent; highway/FA identity). Ped superior vs A4 still limited n (help=2, McNemar not claimed strong).
