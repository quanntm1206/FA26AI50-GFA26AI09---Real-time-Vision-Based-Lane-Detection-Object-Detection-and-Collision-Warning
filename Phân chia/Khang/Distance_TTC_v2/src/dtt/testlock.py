"""Rules for opening a locked Test split (used by scripts/56_test3_confirm.py; pure, so it is unit-tested)."""

IGNORED_UNTRACKED = ("?? .claude/",)


def refusal(lock_exists: bool, porcelain: str, protocol_commit: str):
    """Reason to refuse opening the Test split, or None when every rule holds.
    Rules: the lock file must not exist; the working tree must be clean (untracked .claude/ allowed);
    the protocol must be committed (git log of the protocol file is not empty)."""
    if lock_exists:
        return "lock file exists: this opening has been used"
    dirty = [l for l in porcelain.splitlines() if l.strip() and not l.startswith(IGNORED_UNTRACKED)]
    if dirty:
        return "working tree not clean: " + "; ".join(dirty)
    if not protocol_commit.strip():
        return "protocol not committed"
    return None
