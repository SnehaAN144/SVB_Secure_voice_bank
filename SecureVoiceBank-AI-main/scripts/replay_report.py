"""Summaries use all clips for recall, scored clips for ranking metrics."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "test-results"
CONFIG = ROOT / "SecureVoiceBank-Backend/config/calibration.json"
sys.path.insert(0, str(CONFIG.parents[1]))
from audio.replay import DEFAULT_RULE, likelihood

AI, H = "AI_GENERATED", "HUMAN"


def metrics(rows):
    cm = np.zeros((2, 3), int)
    scored = []
    for r in rows:
        y = int(r["truth"] == "ai")
        cm[y, {H: 0, AI: 1}.get(r["label"], 2)] += 1
        if r["score"] is not None:
            scored.append((y, r["score"]))
    tn, fp, uh = cm[0]
    fn, tp, ua = cm[1]
    hr = tn / max(1, cm[0].sum())
    ar = tp / max(1, cm[1].sum())
    prec = tp / max(1, tp + fp)
    auc = eer = None
    if len(set(y for y, s in scored)) == 2:
        y, s = zip(*scored)
        auc = roc_auc_score(y, s)
        fpr, tpr, _ = roc_curve(y, s)
        eer = np.interp(0, fpr + tpr - 1, fpr)
    n = len(rows)

    def mean(a):
        return np.mean(a) if a else None

    return dict(
        n=n,
        acc=(tn + tp) / n,
        BA=(hr + ar) / 2,
        AI=ar,
        human=hr,
        precision=prec,
        F1=2 * tp / max(1, 2 * tp + fp + fn + ua),
        uncertain=(uh + ua) / n,
        EER=eer,
        AUC=auc,
        first_s=mean([r["first"] for r in rows if r["first"] is not None]),
        GPU_ms=mean([v for r in rows for v in r["latency"]]),
        peak_queue_s=max(r["backlog"] for r in rows),
        matrix=cm.tolist(),
    )


def rate(rows, t, field):
    recall = []
    for c in ("human", "ai"):
        subset = [r for r in rows if r["truth"] == c]
        recall.append(
            sum(
                r[field] is not None and ((r[field] >= t) == (c == "ai"))
                for r in subset
            )
            / len(subset)
        )
    return [sum(recall) / 2, recall[1]]


def fit(rows):
    prev = CONFIG.with_name("calibration.pre-v4.json")
    if not prev.exists():
        prev.write_bytes(CONFIG.read_bytes())
    cfg = json.loads(prev.read_text())
    base = cfg["threshold"]
    clean = [r for r in rows if r["condition"] == "clean" and r["mode"] == "D"]
    sim = [r for r in rows if r["condition"] == "SIMULATED replay" and r["mode"] == "D"]
    for r in clean:
        if r["upload"] is not None:
            r["upload"] /= 100
    results = {}
    for name, data, field in [
        ("upload", clean, "upload"),
        ("live", clean, "score"),
        ("replay", sim, "score"),
    ]:
        grid = [base] + [i / 200 for i in range(1, 200)]
        t = max(grid, key=lambda t: (*rate(data, t, field), -abs(t - base)))
        results[name] = dict(
            candidate=t,
            global_BA_AI=rate(data, base, field),
            candidate_BA_AI=rate(data, t, field),
        )

    # Conservative display guard only. Never promote a score to AI using this margin.
    margin = (cfg["uncertain_high"] - cfg["uncertain_low"]) / 2
    caution = round(max(0, results["replay"]["candidate"] - margin), 4)

    # Test routed thresholds with the mandatory abstention policy held fixed.
    def compare(data, candidate):
        adjusted = []
        for r in data:
            hist = r["history"]
            risks = [likelihood(w["capture_metrics"], DEFAULT_RULE) for w in hist]
            avg = np.mean(risks[-11:]) if risks else 0
            t = (
                results["replay" if avg >= 0.7 else "live"]["candidate"]
                if candidate
                else base
            )
            risk = max(avg, risks[-1] if risks else 0)
            poor = (r["q"] or {}).get("quality_score", 1) < cfg[
                "quality_low_threshold"
            ] or (
                hist and hist[-1]["quality_score"] < 100 * cfg["quality_low_threshold"]
            )
            label = "UNCERTAIN"
            if len(hist) > 1 and r["score"] is not None:
                if r["score"] >= t:
                    label = AI
                elif risk < 0.7 and not poor:
                    label = H
            adjusted.append(dict(r, label=label))
        m = metrics(adjusted)
        return [m["BA"], m["AI"]]

    results["routed"] = {
        k: [compare(d, False), compare(d, True)]
        for k, d in [("clean", clean), ("SIMULATED replay", sim)]
    }

    def improves(pair):
        a, b = pair
        return b[0] > a[0] and b[1] >= a[1]

    ok = all(improves(v) for v in results["routed"].values())
    for name in ("upload", "live", "replay"):
        item = results[name]
        accepted = (
            ok
            if name != "upload"
            else improves([item["global_BA_AI"], item["candidate_BA_AI"]])
        )
        cfg[name + "_threshold"] = item["candidate"] if accepted else base
    cfg["replay_rule"] = dict(DEFAULT_RULE, human_caution_from=caution)
    CONFIG.write_text(json.dumps(cfg, indent=2) + "\n")
    (OUT / "thresholds.json").write_text(json.dumps(results, indent=2))
    print(results)


def report(split):
    if split not in ("val", "test"):
        raise ValueError("Expected val or test")
    rows = [
        json.loads(line) for line in (OUT / (split + ".jsonl")).read_text().splitlines()
    ]
    val = split == "val"
    key = lambda r: (r["mode"] if val else r["group"]) + " / " + r["condition"]
    data = {
        k: metrics([r for r in rows if key(r) == k])
        for k in sorted(set(map(key, rows)))
    }

    def fmt(v):
        return (
            "-" if v is None else str(v) if isinstance(v, (int, list)) else f"{v:.4f}"
        )

    lines = [
        "# " + split + " results",
        "",
        "Rates are fractions. Matrix rows are human and AI. Columns are human, AI and abstained (including listening). Ranking metrics exclude unscored clips. First verdict averages only clips reaching a verdict. GPU time includes pipeline overhead. Queue is a simulated real-time estimate.",
        "",
        "Group | " + " | ".join(next(iter(data.values())).keys()),
        "---|" + "---|" * len(next(iter(data.values()))),
    ]
    lines.extend(k + " | " + " | ".join(map(fmt, v.values())) for k, v in data.items())
    if val:
        if len(rows) < 644 or any(
            len([r for r in rows if r["mode"] == m]) != len(rows) / 7 for m in "ABCDEFG"
        ):
            raise ValueError("Incomplete validation")
        fit(rows)
    else:
        lines += [
            "",
            "## Errors and abstentions",
            "",
            "Source | File | Truth | Verdict | Score | SNR dB | Band Hz | Echo | Quality | Reason",
            "---|" * 9 + "---",
        ]
        for r in rows:
            if r["label"] == dict(ai=AI, human=H)[r["truth"]]:
                continue
            q = r["q"] or {}
            cause = (
                r.get("reason")
                if r["label"] not in (AI, H)
                else "Aggregate on wrong side of threshold"
            )
            lines.append(
                " | ".join(
                    map(
                        str,
                        [
                            key(r),
                            r["file"],
                            r["truth"],
                            r["label"],
                            r["score"],
                            q.get("snr_db"),
                            q.get("bandwidth_hz"),
                            q.get("echo_reverb_score"),
                            q.get("reason_code"),
                            cause,
                        ],
                    )
                )
            )
    (OUT / (split + ".md")).write_text("\n".join(lines) + "\n")
    print("\n".join(lines[: 5 + len(data)]))


if __name__ == "__main__":
    report(sys.argv[1])
