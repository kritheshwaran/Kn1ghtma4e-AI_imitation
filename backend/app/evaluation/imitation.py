"""Held-out imitation evaluation (Phase 4).

    python -m app.evaluation.imitation
    python -m app.evaluation.imitation --json ..\\data\\processed\\imitation_report.json

Question answered: on games the model never trained on, how often does it pick
the move you actually played?

Rules enforced here:
* Game-level split only (same split as the original training script).
* Every model is scored on exactly the same held-out positions.
* A model whose recorded training games overlap the held-out games is REFUSED.
* Positions with no learned legal move count as misses (coverage is reported).
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import chess

from app.ai.perspective import move_to_white_perspective
from app.ai.phase import game_phase
from app.ai.policies import ClassifierPolicy, RankerPolicy
from app.training import dataset

COMMON_MIN_TRAIN_COUNT = 20
NLL_FLOOR = 1e-6
CONF_BUCKETS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0001)]
DEFAULT_CLASSIFIER = dataset.PROJECT_ROOT / "models" / "krith_700" / "move_model.joblib"
DEFAULT_RANKER = (dataset.PROJECT_ROOT / "models" / "krith_700" / "experiments"
                  / "ranker_v1" / "model.joblib")


class Tally:
    def __init__(self):
        self.n = self.covered = self.top1 = self.top3 = 0
        self.prob_sum = self.nll_sum = 0.0

    def add(self, covered, hit1, hit3, prob_actual):
        self.n += 1
        self.covered += covered
        self.top1 += hit1
        self.top3 += hit3
        self.prob_sum += prob_actual
        self.nll_sum += -math.log(max(prob_actual, NLL_FLOOR))

    def summary(self) -> dict:
        n = max(self.n, 1)
        cov = max(self.covered, 1)
        return {
            "positions": self.n,
            "coverage": self.covered / n,
            "top1": self.top1 / n,
            "top1_when_covered": self.top1 / cov if self.covered else None,
            "top3": self.top3 / n,
            "mean_prob_of_actual_move": self.prob_sum / n,
            "mean_nll": self.nll_sum / n,
        }


def move_frequencies(train_positions) -> Counter:
    """How often each (White-perspective) move was played in the TRAINING games."""
    return Counter(
        move_to_white_perspective(p.move, p.color).uci() for p in train_positions
    )


def frequency_class(count: int) -> str:
    if count == 0:
        return "unseen_in_training"
    return "common" if count >= COMMON_MIN_TRAIN_COUNT else "rare"


def rank(probs: Dict[chess.Move, float]):
    return sorted(((m, p) for m, p in probs.items() if p > 0), key=lambda kv: (-kv[1], kv[0].uci()))


def sign_test_p(only_a: int, only_b: int) -> float:
    """Two-sided exact sign test on discordant pairs."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def evaluate(policies: Dict[str, object], test_positions, freq: Counter,
             openings: Optional[Dict[int, str]] = None, min_group: int = 30) -> dict:
    openings = openings or {}
    results = {}
    hits_by_policy = {}
    for name, policy in policies.items():
        overall = Tally()
        groups: Dict[str, Dict[str, Tally]] = defaultdict(lambda: defaultdict(Tally))
        conf = [dict(n=0, hits=0, conf_sum=0.0) for _ in CONF_BUCKETS]
        hits = []
        for pos in test_positions:
            board = pos.board
            actual = pos.move
            probs = policy.probabilities(board)
            ranked = rank(probs)
            covered = bool(ranked)
            hit1 = int(covered and ranked[0][0] == actual)
            hit3 = int(covered and actual in [m for m, _ in ranked[:3]])
            p_actual = float(probs.get(actual, 0.0))
            hits.append(hit1)

            keys = {
                "phase": game_phase(board),
                "colour": "white" if pos.color == chess.WHITE else "black",
                "move_frequency": frequency_class(
                    freq.get(move_to_white_perspective(actual, pos.color).uci(), 0)),
            }
            overall.add(covered, hit1, hit3, p_actual)
            for key, value in keys.items():
                groups[key][value].add(covered, hit1, hit3, p_actual)
            if keys["phase"] == "opening" and pos.game_id in openings:
                groups["opening_family"][openings[pos.game_id]].add(covered, hit1, hit3, p_actual)
            if covered:
                top_p = ranked[0][1]
                for b, (lo, hi) in zip(conf, CONF_BUCKETS):
                    if lo <= top_p < hi:
                        b["n"] += 1
                        b["hits"] += hit1
                        b["conf_sum"] += top_p
                        break

        grouped = {}
        for key, sub in groups.items():
            items = {k: t.summary() for k, t in sub.items()}
            if key == "opening_family":
                items = {k: v for k, v in items.items() if v["positions"] >= min_group}
            grouped[key] = dict(sorted(items.items()))
        results[name] = {
            "overall": overall.summary(),
            "by": grouped,
            "confidence": [
                {"range": f"{lo:.1f}-{min(hi, 1.0):.1f}", "positions": b["n"],
                 "mean_confidence": b["conf_sum"] / b["n"] if b["n"] else None,
                 "accuracy": b["hits"] / b["n"] if b["n"] else None}
                for (lo, hi), b in zip(CONF_BUCKETS, conf)
            ],
        }
        hits_by_policy[name] = hits

    names = list(policies)
    paired = None
    if len(names) >= 2:
        a, b = hits_by_policy[names[0]], hits_by_policy[names[1]]
        only_a = sum(1 for x, y in zip(a, b) if x and not y)
        only_b = sum(1 for x, y in zip(a, b) if y and not x)
        paired = {
            "baseline": names[0], "candidate": names[1],
            "only_baseline_correct": only_a, "only_candidate_correct": only_b,
            "both_correct": sum(1 for x, y in zip(a, b) if x and y),
            "neither_correct": sum(1 for x, y in zip(a, b) if not x and not y),
            "sign_test_p_value": sign_test_p(only_a, only_b),
        }
        base_o, cand_o = results[names[0]]["overall"], results[names[1]]["overall"]
        better = (cand_o["top1"] > base_o["top1"] and cand_o["mean_nll"] < base_o["mean_nll"]
                  and paired["sign_test_p_value"] < 0.05)
        paired["candidate_clearly_better"] = bool(better)
    return {"policies": results, "paired_comparison": paired}


def check_no_leak(policy, test_game_ids) -> Optional[str]:
    meta = getattr(policy, "metadata", {}) or {}
    trained = meta.get("trained_game_ids")
    if meta.get("refit_all"):
        return "trained on ALL games (refit_all); it cannot be evaluated on held-out games"
    if trained is not None and set(trained) & set(test_game_ids):
        return "its recorded training games overlap the held-out games"
    return None


def pct(x):
    return "n/a" if x is None else f"{x * 100:5.1f}%"


def format_report(report: dict) -> str:
    d = report["dataset"]
    lines = ["", "=" * 72, "HISTORICAL IMITATION EVALUATION (held-out games)", "=" * 72,
             f"Games:      train {d['train_games']}  |  held-out {d['test_games']}",
             f"Positions:  train {d['train_positions']}  |  held-out {d['test_positions']}  "
             f"(White {d['test_white_positions']}, Black {d['test_black_positions']})",
             f"Split: GroupShuffleSplit(seed={d['seed']}, test_size={d['test_size']}), game-level"]
    if "classifier_ceiling" in d:
        lines.append(f"Original classifier: {d['classifier_classes']} move classes; only "
                     f"{pct(d['classifier_ceiling'])} of held-out moves exist among them "
                     f"(hard ceiling on its top-1).")
    for w in report.get("warnings", []):
        lines.append(f"WARNING: {w}")
    lines.append("")
    for name, r in report["policies"].items():
        o = r["overall"]
        lines += [f"--- {name} ---",
                  f"coverage {pct(o['coverage'])} | top-1 {pct(o['top1'])} | "
                  f"top-1 when covered {pct(o['top1_when_covered'])} | top-3 {pct(o['top3'])} | "
                  f"mean prob of your move {o['mean_prob_of_actual_move']:.3f} | NLL {o['mean_nll']:.2f}"]
        for key in ("phase", "colour", "move_frequency", "opening_family"):
            if key in r["by"] and r["by"][key]:
                lines.append(f"  by {key}:")
                for label, s in r["by"][key].items():
                    lines.append(f"    {label:28s} n={s['positions']:5d}  cov {pct(s['coverage'])}  "
                                 f"top-1 {pct(s['top1'])}  top-3 {pct(s['top3'])}")
        lines.append("  confidence (top-1 probability bucket -> real accuracy):")
        for c in r["confidence"]:
            lines.append(f"    {c['range']:9s} n={c['positions']:5d}  mean conf {pct(c['mean_confidence'])}  "
                         f"accuracy {pct(c['accuracy'])}")
        lines.append("")
    pc = report.get("paired_comparison")
    if pc:
        lines += ["--- same positions, head to head ---",
                  f"only {pc['baseline']} right: {pc['only_baseline_correct']} | "
                  f"only {pc['candidate']} right: {pc['only_candidate_correct']} | "
                  f"both: {pc['both_correct']} | neither: {pc['neither_correct']}",
                  f"sign test p-value: {pc['sign_test_p_value']:.4f}",
                  "VERDICT: candidate is clearly better (higher top-1, lower NLL, p<0.05)"
                  if pc["candidate_clearly_better"] else
                  "VERDICT: NOT clearly better - keep the current model as default"]
    return "\n".join(lines)


def build_policies(args, test_game_ids, warnings):
    policies = {}
    if Path(args.classifier).exists():

        classifier = ClassifierPolicy(args.classifier)

        problem = check_no_leak(
            classifier,
            test_game_ids
        )

        if problem:
            warnings.append(
                f"Classifier excluded: {problem}."
            )
        else:
            policies["classifier (combined baseline)"] = classifier

    else:
        warnings.append(
            f"Classifier not found at {args.classifier}"
        )
    if Path(args.ranker).exists():
        ranker = RankerPolicy(args.ranker)
        problem = check_no_leak(ranker, test_game_ids)
        if problem:
            warnings.append(f"Ranker excluded: {problem}.")
        else:
            policies["ranker (experimental)"] = ranker
    else:
        warnings.append(f"Experimental ranker not found at {args.ranker}")
    return policies


def run(args) -> dict:
    positions, stats = dataset.load_user_positions(args.positions)
    train_idx, test_idx = dataset.split_by_game(positions, args.test_size, args.seed)
    train_pos = [positions[i] for i in train_idx]
    test_pos = [positions[i] for i in test_idx]
    if args.limit:
        test_pos = test_pos[: args.limit]
    summary = dataset.split_summary(positions, train_idx, test_idx)
    summary.update(seed=args.seed, test_size=args.test_size,
                   invalid_records_skipped=stats.invalid_records)

    games = dataset.load_games(args.positions)
    openings = dataset.opening_keys(games)
    warnings: List[str] = []
    policies = build_policies(args, {p.game_id for p in test_pos}, warnings)
    freq = move_frequencies(train_pos)

    clf = policies.get("classifier (original)")
    if clf is not None:
        known = set(clf.model.classes_)
        summary["classifier_classes"] = clf.n_classes
        summary["classifier_ceiling"] = sum(
            move_to_white_perspective(p.move, p.color).uci() in known for p in test_pos
        ) / max(len(test_pos), 1)
    if not policies:
        raise SystemExit("No models available to evaluate.")
    report = evaluate(policies, test_pos, freq, openings)
    report["dataset"] = summary
    report["warnings"] = warnings
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--positions", default=str(dataset.DEFAULT_POSITIONS_FILE))
    p.add_argument("--classifier", default=str(DEFAULT_CLASSIFIER))
    p.add_argument("--ranker", default=str(DEFAULT_RANKER))
    p.add_argument("--seed", type=int, default=dataset.SPLIT_SEED)
    p.add_argument("--test-size", type=float, default=dataset.SPLIT_TEST_SIZE)
    p.add_argument("--limit", type=int, default=0, help="Evaluate only the first N held-out positions")
    p.add_argument("--json", default=None, help="Also write the full report to this JSON file")
    args = p.parse_args(argv)
    report = run(args)
    print(format_report(report))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"\nFull report written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
