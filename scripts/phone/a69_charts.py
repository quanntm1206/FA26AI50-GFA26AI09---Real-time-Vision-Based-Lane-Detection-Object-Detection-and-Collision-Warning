"""amendment 69 report charts, drawn from the numbers recorded in app_fps_protocol_v1.json (amendment_69.result_*); the data behind
every chart is written as CSV next to the PNG.

  python scripts/phone/a69_charts.py --out docs/reports/app/v69_assets
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PROTO = Path(__file__).resolve().parents[2] / "docs" / "reports" / "app" / "app_fps_protocol_v1.json"


def headway_table(r69c: dict) -> pd.DataFrame:
    rows = []
    for h in ("0.6", "0.8", "1.0"):
        row = {"h_s": float(h), "a73_onsets_per_h": r69c["a73_pooled_rate_per_h"][f"h{h}"]}
        for g in ("8", "12", "20"):
            d = r69c["descriptive_all_lbrake"][f"g{g}_h{h}"]
            row[f"carla_gap{g}_share_on_tc_minus_1p2"] = d["on_at_tc_minus_1p2"] / d["n"]
        rows.append(row)
    return pd.DataFrame(rows)


def brake_table(r69d: dict) -> pd.DataFrame:
    gate = {"carla_car_test": 0.90, "a73_car": 0.80, "a73_two_wheeler": None}
    return pd.DataFrame([{"set": k, "n": v["n"], "tp": v["tp"], "fp": v["fp"], "fn": v["fn"], "tn": v["tn"], "precision": v["precision"],
                          "recall": v["recall"], "f1_on": v["f1_on"], "gate_f1": gate[k]} for k, v in r69d["scores"].items()])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    r = json.loads(PROTO.read_text(encoding="utf-8"))["amendment_69"]

    hw = headway_table(r["result_69c"])
    hw.to_csv(a.out / "a69c_headway.csv", index=False)
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.bar(hw.h_s - 0.04, hw.a73_onsets_per_h, width=0.07, color="#888", label="A73: lần bật / giờ")
    ax1.axhline(6, color="#888", ls="--", lw=1)
    ax1.text(1.06, 6.2, "trần 6 /h", color="#555", fontsize=9, ha="right")
    ax1.set_xlabel("ngưỡng headway h (s)")
    ax1.set_ylabel("A73: lần bật / giờ")
    ax2 = ax1.twinx()
    for g, c in (("8", "#c0392b"), ("12", "#e67e22"), ("20", "#2980b9")):
        ax2.plot(hw.h_s + 0.04, hw[f"carla_gap{g}_share_on_tc_minus_1p2"], "o-", color=c, label=f"CARLA gap {g} m")
    ax2.axhline(0.8, color="#c0392b", ls=":", lw=1)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("CARLA LBRAKE: tỉ lệ bật ≥ 1.2 s trước va chạm")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax1.set_xticks(hw.h_s)
    ax1.set_title("69c cảnh báo bám đuôi: tần suất trên A73 và độ sớm trong CARLA")
    fig.tight_layout()
    fig.savefig(a.out / "a69c_headway.png", dpi=150)
    plt.close(fig)

    bt = brake_table(r["result_69d"])
    bt.to_csv(a.out / "a69d_brake_light.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    names = {"carla_car_test": "CARLA test\nxe hơi", "a73_car": "A73\nxe hơi", "a73_two_wheeler": "A73 xe 2 bánh\n(mô tả)"}
    x = range(len(bt))
    ax.bar(x, bt.f1_on, color=["#2980b9", "#c0392b", "#999"])
    for i, row in bt.iterrows():
        ax.text(i, row.f1_on + 0.02, f"{row.f1_on:.2f}", ha="center")
        if row.gate_f1 == row.gate_f1 and row.gate_f1 is not None:
            ax.hlines(row.gate_f1, i - 0.4, i + 0.4, colors="k", linestyles="--")
            ax.text(i + 0.42, row.gate_f1, f"gate {row.gate_f1:.2f}", va="center", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels([names[s] for s in bt["set"]])
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 (đèn phanh bật)")
    ax.set_title("69d classifier đèn phanh (train CARLA, xe hơi)")
    fig.tight_layout()
    fig.savefig(a.out / "a69d_brake_light.png", dpi=150)
    plt.close(fig)
    print("charts written to", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
