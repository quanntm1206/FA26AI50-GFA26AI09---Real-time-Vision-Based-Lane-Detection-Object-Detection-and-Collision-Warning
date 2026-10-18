# Experiment branch map (local only — not pushed)

| Branch | Tip | Content |
|---|---|---|
| `exp/ttc-proof` | real TTC A0–A5 + AFK summary | runner/real results/CCD/power |
| `exp/tracking-p2` | P2 selection KEEP v2 | boxmot_track + decision JSON |
| `exp/lily-research` | Lily round 2 | LILY_RESEARCH.md only |
| `exp/ttc-proof-afk-bundle` | full AFK snapshot | all topics in one commit (backup) |
| `exp/mono-ranging-papers` | prior | mono-ranging (unchanged) |

Worktree checked out on: `exp/ttc-proof`.

## Handoff (AFK6)
- TTC entry: [`BRANCH_README.md`](BRANCH_README.md)
- Tracking P2: branch `exp/tracking-p2` (separate worktree)
- Lily: branch `exp/lily-research`

## Low disk across branches
Do not keep crash_v2 + KITTI + BDD extracted at once if free space is tight. See [DISK_STAGED_WORKFLOW.md](DISK_STAGED_WORKFLOW.md).
