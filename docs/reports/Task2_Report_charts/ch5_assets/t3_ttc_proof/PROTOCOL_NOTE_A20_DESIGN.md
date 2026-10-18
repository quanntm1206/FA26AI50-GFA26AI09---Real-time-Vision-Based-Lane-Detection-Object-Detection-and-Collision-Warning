# PROTOCOL_NOTE_A20_DESIGN

Updated: 2026-10-18T12:47:44.026295+00:00

## Question
Can PED-gated nearest-person (A19 mechanism) keep ped silent gain while matching A4 exactly on highway/FA?

## Mechanism
A19 applied `min_ttc=2.2` to FcwScale car warnings → highway hurt_n=2 and FA onsets 16 vs A4 10.
A20: if episode scenario is not PED → delegate to A4 with debounce=2; if PED → A19 nearest-person stack (thr=3.5, debounce=1, min_ttc=2.2).

## Holdout / sandwich
- ped14: A20=A19=0.643 vs A4=0.571; help=1 hurt=0 (ep007)
- highway_test: A20 avoid and warn times == A4
- fa_test_v2: A20 onsets == A4 (10; 3.337/10min)
- McNemar ped p=1.0 (n_discordant=1) — superior remains weak→moderate

## Decision
`established_deployable=True` iff ped gain preserved and highway/FA identity to A4.
