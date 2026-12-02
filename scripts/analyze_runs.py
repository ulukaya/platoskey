#!/usr/bin/env python3
"""Write docs/FINDINGS.md from the registry's cards and published evidence.

This script is the only source of the numbers quoted in the README and in launch copy. It reads
``registry/cards/<id>.card.json`` and ``registry/evidence/<id>/`` (see scripts/publish_registry.py),
uses nothing but the standard library, and its output is a pure function of those files.

    python scripts/analyze_runs.py [--registry registry] [--out docs/FINDINGS.md]
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from itertools import combinations
from math import comb
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REGIMES = {
    "base_to_base": "base → base",
    "instruct_to_instruct_raw": "instruct → instruct, raw completion",
    "instruct_to_instruct_chat": "instruct → instruct, chat template",
    "base_to_instruct": "base → instruct (chat template)",
    "instruct_to_base": "instruct (chat template) → base",
    "out_of_domain": "out of domain",
    "in_domain_index_sample": "own index sample",
}
CONTROLS = ("shuffled_control", "random_orthogonal", "mean_key")
VARIANTS = {"scaled_procrustes": "with target mean", "scaled_procrustes_no_mu_tgt": "without target mean"}


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def num(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def short(model_id: str) -> str:
    return model_id.split("/")[-1]


def family(model_id: str) -> str:
    """Model name without its instruct suffix, so a base model and its instruct variant group together."""
    return re.sub(r"-(instruct|it)$", "", short(model_id).lower())


def spans(layers) -> str:
    """Compact list of layers: [3, 4, 5, 9] -> '3–5, 9'."""
    out, layers = [], sorted(set(layers))
    while layers:
        end = 0
        while end + 1 < len(layers) and layers[end + 1] == layers[end] + 1:
            end += 1
        out.append(str(layers[0]) if end == 0 else f"{layers[0]}–{layers[end]}")
        layers = layers[end + 1:]
    return ", ".join(out)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b and c discordant pairs."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|",
            *("| " + " | ".join(row) + " |" for row in rows), ""]


def load(registry: Path) -> list[dict]:
    """Cards written by a platoskey harness that have published evidence, with that evidence attached."""
    runs = []
    for path in sorted((registry / "cards").glob("*.card.json")):
        card = json.loads(path.read_text(encoding="utf-8"))
        evidence = registry / "evidence" / card["id"]
        harness = (card["evaluation"].get("secondary_metrics") or {}).get("protocol.harness")
        if not harness or not (evidence / "summary.json").is_file():
            continue
        run = {"card": card, "id": card["id"], "ev": card["evaluation"], "sm": card["evaluation"]["secondary_metrics"],
               "summary": json.loads((evidence / "summary.json").read_text(encoding="utf-8"))}
        for name in ("layer_grid", "learning_curve"):
            if (evidence / f"{name}.json").is_file():
                run[name] = json.loads((evidence / f"{name}.json").read_text(encoding="utf-8"))
        log = evidence / "results.jsonl.gz"
        if log.is_file():
            with gzip.open(log, "rt", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            run["transfer"] = {r["fact_a_id"]: r["correct"] for r in rows if r.get("condition") == "transfer"}
        runs.append(run)
    return runs


def within_1se(run: dict) -> list[dict]:
    pick = run["summary"]["layer_selection"]
    return [c for c in run["layer_grid"] if c["val_transfer_accuracy"] >= pick["val_transfer_accuracy"] - pick["se"]]


def llm_sections(llm: list[dict]) -> list[str]:
    out = ["## 1. LLM factual transfer", "",
           "One hidden state of the donor, at the last subject token, is mapped with a rotation, one global scale and the "
           "two means, and written into the recipient while it reads a different subject. Transfer is the share of held-out "
           "test pairs where the recipient then gives the donor subject's answer. Facts are CounterFact with answers that "
           "leak from the subject removed, split by subject; the key is fit on the training split, the layer pair is "
           "chosen on validation, and the test split is scored once. Self-swap patches the recipient's own state for the "
           "same fact at the same layer. It needs no cross-model map, so transfer is read as a share of it; it is a "
           "measured reference, not a ceiling.", ""]
    rows = []
    for r in llm:
        ev, b = r["ev"], r["ev"]["baselines"]
        top = max(CONTROLS, key=lambda c: b.get(c) or 0.0)
        rows.append([f"`{r['id']}`", f"{short(r['card']['donor']['model_id'])} → {short(r['card']['recipient']['model_id'])}",
                     REGIMES.get(r["card"]["regime"], r["card"]["regime"]),
                     f"{r['card']['donor']['layer']} → {r['card']['recipient']['layer']}",
                     f"{pct(ev['score'])} ({pct(ev['ci_95'][0])}–{pct(ev['ci_95'][1])})", pct(b.get("self_swap")),
                     pct(ev["score"] / b["self_swap"], 0) if b.get("self_swap") else "n/a",
                     f"{pct(b.get(top))} ({top.replace('_', ' ')})", str(ev["n_eval"])])
    out += table(["Card", "Donor → recipient", "Regime", "Layers", "Transfer (95% CI)", "Self-swap", "Share of self-swap",
                  "Highest control", "Test pairs"], rows)

    out += ["### Global scale", "",
            "Published keys use the norm-ratio scale of the original method. The same rotation with the least-squares "
            "scale is scored on the same test pairs.", ""]
    rows = []
    for r in llm:
        mode = r["sm"].get("scale_mode")
        alt = next((k for k in r["ev"]["baselines"] if k.endswith("_scale")), None)
        if mode and alt:
            rows.append([f"`{r['id']}`", f"{pct(r['ev']['score'])} ({mode.replace('_', ' ')})",
                         f"{pct(r['ev']['baselines'][alt])} ({alt[:-len('_scale')].replace('_', ' ')})"])
    out += table(["Card", "Published key", "Other scale"], rows)

    out += ["### Facts the recipient misses", "",
            "Test facts the donor answers and the recipient does not, patched with the mapped donor state. This counts "
            "every miss. It is not the dark-memory rate of the original work, which first keeps only misses the recipient "
            "can be shown to store.", ""]
    out += table(["Card", "Recovered", "Shuffled control", "Mean-key control", "Misses"],
                 [[f"`{r['id']}`", f"{pct(r['sm'].get('miss_recovery'))} ({r['sm'].get('miss_recovery_k')})",
                   pct(r["sm"].get("miss_recovery_shuffled_control")), pct(r["sm"].get("miss_recovery_mean_key")),
                   str(r["sm"].get("miss_recovery_n"))] for r in llm])

    out += ["## 2. How well are the layers determined?", "",
            "The layer pair is the validation maximum over a grid. A cell within one standard error of the maximum cannot "
            "be told apart from it on that validation set, so the columns below give every donor and recipient layer "
            "that appears in such a cell. A selection on the edge of the searched range means the best layer may lie "
            "outside it.", ""]
    rows = []
    for r in llm:
        pick, ties = r["summary"]["layer_selection"], within_1se(r)
        searched = pick["searched"]
        rows.append([f"`{r['id']}`", f"{pick['l_donor']} → {pick['l_recip']}",
                     f"{pct(pick['val_transfer_accuracy'])} ± {pct(pick['se'])}", str(r["summary"]["n"]["val_pairs"]),
                     f"{pick['n_cells']} (donor {spans(searched['donor'])}, recipient {spans(searched['recipient'])})",
                     str(len(ties)), spans(c["l_donor"] for c in ties), spans(c["l_recip"] for c in ties),
                     ", ".join(pick["edges"]).replace("_", " ") or "no"])
    out += table(["Card", "Selected", "Validation accuracy ± SE", "Validation pairs", "Cells searched", "Cells within 1 SE",
                  "Donor layers within 1 SE", "Recipient layers within 1 SE", "On search edge"], rows)

    groups: dict[tuple[str, str], list[dict]] = {}
    for r in llm:
        groups.setdefault((family(r["card"]["donor"]["model_id"]), family(r["card"]["recipient"]["model_id"])), []).append(r)
    groups = {k: sorted(v, key=lambda r: list(REGIMES).index(r["card"]["regime"])) for k, v in sorted(groups.items()) if len(v) > 1}

    out += ["### Same model pair under different regimes", "",
            "If instruction tuning or the chat template moved the useful layers, the ranges of one regime would not "
            "overlap those of another.", ""]
    rows, overlaps = [], []
    for (donor, recip), members in groups.items():
        ranges = {r["id"]: ({c["l_donor"] for c in within_1se(r)}, {c["l_recip"] for c in within_1se(r)}) for r in members}
        for a, b in combinations(members, 2):
            d = bool(ranges[a["id"]][0] & ranges[b["id"]][0])
            rc = bool(ranges[a["id"]][1] & ranges[b["id"]][1])
            overlaps.append(d and rc)
            rows.append([f"{donor} → {recip}", f"`{a['id']}` vs `{b['id']}`",
                         f"{spans(ranges[a['id']][0])} vs {spans(ranges[b['id']][0])}", "yes" if d else "no",
                         f"{spans(ranges[a['id']][1])} vs {spans(ranges[b['id']][1])}", "yes" if rc else "no"])
    out += table(["Pair", "Runs", "Donor layers within 1 SE", "Overlap", "Recipient layers within 1 SE", "Overlap"], rows)

    out += ["## 3. Does the regime change transfer on the same facts?", "",
            "Two runs of the same model pair are compared on the test facts both of them scored (the fact whose state is "
            "transferred; the prompt it is patched into can differ between runs). Discordant facts transfer in one run "
            "only; the p-value is the exact two-sided McNemar test on them.", ""]
    rows, significant = [], []
    for (donor, recip), members in groups.items():
        for a, b in combinations(members, 2):
            common = sorted(set(a["transfer"]) & set(b["transfer"]))
            if not common:
                continue
            only_a = sum(a["transfer"][f] and not b["transfer"][f] for f in common)
            only_b = sum(b["transfer"][f] and not a["transfer"][f] for f in common)
            p = mcnemar_exact(only_a, only_b)
            significant.append(p < 0.05)
            rows.append([f"{donor} → {recip}", f"`{a['id']}`", f"`{b['id']}`", str(len(common)),
                         pct(sum(a["transfer"][f] for f in common) / len(common)),
                         pct(sum(b["transfer"][f] for f in common) / len(common)), str(only_a), str(only_b), f"{p:.3f}"])
    out += table(["Pair", "Run A", "Run B", "Common facts", "Transfer A", "Transfer B", "A only", "B only", "McNemar p"], rows)

    tied = sum(len(within_1se(r)) > 1 for r in llm)
    edge = sum(r["summary"]["layer_selection"]["on_grid_edge"] for r in llm)
    out += ["### Summary", "",
            f"- Layer selection: in {tied} of {len(llm)} runs more than one grid cell is within one standard error of the "
            f"selected one; {edge} of {len(llm)} selections sit on the edge of the searched range.",
            f"- Regime and layers: the within-1-SE layer ranges overlap on both sides in {sum(overlaps)} of {len(overlaps)} "
            "same-pair comparisons.",
            f"- Regime and transfer: {sum(significant)} of {len(significant)} same-pair comparisons differ at p < 0.05 "
            "(exact McNemar, not corrected for multiple comparisons).", ""]
    return out


def native(run: dict) -> tuple[str, float]:
    """The score the mapped setup is measured against: the model that owns the index being searched."""
    name = "old_native" if run["card"]["direction"] == "query_to_old_index" else "new_native"
    return name, run["ev"]["baselines"][name]


def embedding_sections(emb: list[dict]) -> list[str]:
    out = ["## 4. Embedding migration", "",
           "`query_to_old_index`: the index keeps the old model's vectors and queries from the new model are mapped into "
           "it. `doc_to_new_index`: the old document vectors are mapped into the new model's space and queries are "
           "encoded by the new model. Retention is nDCG@10 relative to the same retrieval done natively by the model "
           "that owns the searched space. Calibration is either out of domain (general news text) or a sample of the "
           "index's own documents, embedded by both models; no query and no relevance label is used in either. Whether "
           "the published key adds the target mean is decided on the calibration hold-out, and the other choice is "
           "reported next to it.", ""]
    rows = []
    for r in emb:
        ev, sm, card = r["ev"], r["sm"], r["card"]
        ref_name, ref = native(r)
        other = next(v for v in VARIANTS if v != sm["selected_variant"])
        rows.append([f"`{r['id']}`", f"{short(card['donor']['model_id'])} → {short(card['recipient']['model_id'])}",
                     card["direction"].replace("_", " "), ev["dataset_id"],
                     f"{REGIMES.get(card['regime'], card['regime'])}, {card['calibration']['n_samples']} texts",
                     VARIANTS[sm["selected_variant"]], f"{num(ev['score'])} ({num(ev['ci_95'][0])}–{num(ev['ci_95'][1])})",
                     f"{num(ref)} ({ref_name.replace('_', ' ')})", pct(ev["score"] / ref, 0),
                     num(ev["baselines"].get(other)), num(ev["baselines"].get("ridge")), num(ev["baselines"].get("shuffled_control"))])
    out += table(["Card", "Mapped → target", "Direction", "Dataset", "Calibration", "Published variant", "nDCG@10 (95% CI)",
                  "Native", "Retention", "Other variant", "Ridge", "Shuffled"], rows)

    groups: dict[tuple, dict[str, dict]] = {}
    for r in emb:
        card = r["card"]
        key = (short(card["donor"]["model_id"]), short(card["recipient"]["model_id"]), card["direction"], r["ev"]["dataset_id"])
        groups.setdefault(key, {})[card["regime"]] = r
    rows, gains = [], []
    for (donor, recip, direction, dataset), by_regime in sorted(groups.items()):
        if {"out_of_domain", "in_domain_index_sample"} <= set(by_regime):
            ood, own = by_regime["out_of_domain"], by_regime["in_domain_index_sample"]
            ret = [r["ev"]["score"] / native(r)[1] for r in (ood, own)]
            gains.append(ret)
            rows.append([f"{donor} → {recip}", direction.replace("_", " "), dataset,
                         f"{pct(ret[0], 0)} ({ood['card']['calibration']['n_samples']} texts)",
                         f"{pct(ret[1], 0)} ({own['card']['calibration']['n_samples']} documents, "
                         f"{pct(own['sm'].get('calib_fraction_of_index'), 0)} of the index)"])
    out += ["### Out-of-domain text or a sample of the index", ""]
    out += table(["Mapped → target", "Direction", "Dataset", "Retention, out of domain", "Retention, own index sample"], rows)

    out += ["### Calibration size", "",
            "Test nDCG@10 of both variants when the key is fit on the first n calibration texts, and the variant the "
            "calibration hold-out prefers at that size (by reciprocal rank; the last row of each card is the published "
            "key).", ""]
    rows, agree = [], []
    for r in emb:
        for point in r["learning_curve"]["points"]:
            ndcg, mrr = point["ndcg_at_10"], point["holdout_mrr"]
            published = point["n"] == r["card"]["calibration"]["n_samples"]
            preferred = r["sm"]["selected_variant"] if published else max(VARIANTS, key=lambda v: mrr[v])
            agree.append(ndcg[preferred] >= max(ndcg.values()))
            rows.append([f"`{r['id']}`", str(point["n"]), num(ndcg["scaled_procrustes"]), num(ndcg["scaled_procrustes_no_mu_tgt"]),
                         VARIANTS[preferred], "yes" if agree[-1] else "no"])
    out += table(["Card", "n", "With target mean", "Without target mean", "Hold-out prefers", "Also better on test"], rows)

    out += ["### Summary", ""]
    if gains:
        out.append(f"- Retention with out-of-domain calibration ranges from {pct(min(g[0] for g in gains), 0)} to "
                   f"{pct(max(g[0] for g in gains), 0)}; with a sample of the index's own documents, from "
                   f"{pct(min(g[1] for g in gains), 0)} to {pct(max(g[1] for g in gains), 0)}. The own-index sample retains "
                   f"more in {sum(g[1] > g[0] for g in gains)} of {len(gains)} pairs.")
    out += [f"- The calibration hold-out prefers the variant that is also better on the test queries in {sum(agree)} of "
            f"{len(agree)} (card, size) points.", ""]
    return out


def render(registry: Path) -> str:
    runs = load(registry)
    llm = [r for r in runs if r["card"]["track"] == "llm"]
    emb = [r for r in runs if r["card"]["track"] == "embeddings"]
    commits = sorted({r["ev"].get("evaluator_commit") or "unknown" for r in runs})
    out = ["# Findings", "",
           "Generated by `scripts/analyze_runs.py` from `registry/cards/` and `registry/evidence/`. Do not edit this file: "
           "change the data or the script and regenerate it. Every number can be recomputed from the per-example logs in "
           "`registry/evidence/<card id>/`, and `platoskey reproduce` repeats a card's test from scratch.", "",
           f"{len(llm)} LLM runs and {len(emb)} embedding runs, single seed, small open models "
           f"(evaluator commit{'s' if len(commits) > 1 else ''} {', '.join(f'`{c[:12]}`' for c in commits)}).", ""]
    if llm:
        out += llm_sections(llm)
    if emb:
        out += embedding_sections(emb)
    return "\n".join(out).rstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--registry", type=Path, default=REPO / "registry")
    parser.add_argument("--out", type=Path, default=REPO / "docs" / "FINDINGS.md")
    args = parser.parse_args(argv)
    text = render(args.registry)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f".{args.out.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(args.out)
    print(f"wrote {args.out} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
