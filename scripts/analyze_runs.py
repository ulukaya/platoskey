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


def points(x: float) -> str:
    return f"{100 * x:.1f}"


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


def pval(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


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
        if (evidence / "results.jsonl.gz").is_file():
            run["transfer"] = transfer_outcomes(evidence / "results.jsonl.gz")
        run["seeds"] = {int(run["summary"].get("seed", 0)): {"summary": run["summary"], "transfer": run.get("transfer")}}
        for rep in sorted((evidence / "replicates").glob("seed*/summary.json")):
            other = {"summary": json.loads(rep.read_text(encoding="utf-8")), "transfer": None}
            if (rep.parent / "results.jsonl.gz").is_file():
                other["transfer"] = transfer_outcomes(rep.parent / "results.jsonl.gz")
            run["seeds"][int(rep.parent.name[len("seed"):])] = other
        runs.append(run)
    return runs


def transfer_outcomes(log: Path) -> dict[str, bool]:
    with gzip.open(log, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {r["fact_a_id"]: r["correct"] for r in rows if r.get("condition") == "transfer"}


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

    out += ["### Calibration facts", "",
            "Published keys are fit on the training facts both models recall, as in the original method. The same "
            "layers fit on every training fact are scored on the same test pairs.", ""]
    rows = []
    for r in llm:
        alt = next((k for k in r["ev"]["baselines"] if k.startswith("fit_")), None)
        if alt:
            n_all, n_fit = r["sm"]["n_train_all"], r["card"]["calibration"]["n_samples"]
            known = r["sm"]["fit_facts"] == "jointly_known"
            rows.append([f"`{r['id']}`", f"{pct(r['ev']['score'])} ({n_fit} facts, {'both recall' if known else 'all'})",
                         f"{pct(r['ev']['baselines'][alt])} ({n_all if known else 'both recall'}"
                         f"{' facts, all' if known else ''})"])
    out += table(["Card", "Published key", "Other calibration set"], rows)

    out += ["### Self-swap depends on the layer", "",
            "Self-swap is measured at the recipient layer the key was selected for. On validation pairs it is also "
            "scored at every searched recipient layer. A selected layer where self-swap is weaker than at its best "
            "layer lowers the reference; the summary below says how far that accounts for transfer above self-swap.", ""]
    out += table(["Card", "Recipient layer", "Validation transfer there", "Validation self-swap there",
                  "Best validation self-swap", "At layer"],
                 [[f"`{r['id']}`", str(r["card"]["recipient"]["layer"]), pct(r["summary"]["layer_selection"]["val_transfer_accuracy"]),
                   pct(r["sm"]["val_self_swap_at_selected"]), pct(r["sm"]["val_self_swap_best"]),
                   str(r["sm"]["val_self_swap_best_layer"])] for r in llm])
    out += ["### Facts the recipient misses", "",
            "Eligible test facts (after outlier and same-relation pairing filters) that the donor answers and the "
            "recipient does not, patched with the mapped donor state. It is not the dark-memory rate of the original "
            "work, which first keeps only misses the recipient can be shown to store.", ""]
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
    rows, significant, chat_higher = [], [], []
    for (donor, recip), members in groups.items():
        for a, b in combinations(members, 2):
            common = sorted(set(a["transfer"]) & set(b["transfer"]))
            if not common:
                continue
            only_a = sum(a["transfer"][f] and not b["transfer"][f] for f in common)
            only_b = sum(b["transfer"][f] and not a["transfer"][f] for f in common)
            p = mcnemar_exact(only_a, only_b)
            significant.append(p < 0.05)
            if p < 0.05:
                chat_higher.append(b["card"]["regime"] == "instruct_to_instruct_chat" and only_b > only_a)
            rows.append([f"{donor} → {recip}", f"`{a['id']}`", f"`{b['id']}`", str(len(common)),
                         pct(sum(a["transfer"][f] for f in common) / len(common)),
                         pct(sum(b["transfer"][f] for f in common) / len(common)), str(only_a), str(only_b), pval(p)])
    out += table(["Pair", "Run A", "Run B", "Common facts", "Transfer A", "Transfer B", "A only", "B only", "McNemar p"], rows)

    seeds = sorted({s for r in llm for s in r["seeds"]})
    if len(seeds) > 1:
        out += ["### Across seeds", "",
                "Each seed draws its own train, validation and test subjects, searches the layers again and fits a new "
                "key. The published card is seed 0.", ""]
        rows = []
        for r in llm:
            per = [r["seeds"][s]["summary"] for s in sorted(r["seeds"])]
            rows.append([f"`{r['id']}`", str(len(per)), ", ".join(pct(s["accuracy"]["transfer"]) for s in per),
                         ", ".join(pct(s["accuracy"]["self_swap"]) for s in per),
                         ", ".join(f"{s['l_donor']} → {s['l_recip']}" for s in per)])
        out += table(["Card", "Seeds", "Transfer", "Self-swap", "Selected layers"], rows)
        rows, seeded = [], []
        for (donor, recip), members in groups.items():
            for a, b in combinations(members, 2):
                ps = []
                for s in sorted(set(a["seeds"]) & set(b["seeds"])):
                    ta, tb = a["seeds"][s]["transfer"], b["seeds"][s]["transfer"]
                    common = sorted(set(ta or {}) & set(tb or {}))
                    if common:
                        ps.append(mcnemar_exact(sum(ta[f] and not tb[f] for f in common), sum(tb[f] and not ta[f] for f in common)))
                seeded += [p < 0.05 for p in ps]
                rows.append([f"{donor} → {recip}", f"`{a['id']}` vs `{b['id']}`", ", ".join(pval(p) for p in ps)])
        out += ["The same-facts comparison of section 3, repeated on every seed (exact McNemar p per seed):", ""]
        out += table(["Pair", "Runs", "p per seed"], rows)
        out += [f"{sum(seeded)} of {len(seeded)} (comparison, seed) pairs differ at p < 0.05.", ""]

    tied = sum(len(within_1se(r)) > 1 for r in llm)
    edge = sum(r["summary"]["layer_selection"]["on_grid_edge"] for r in llm)
    score = [r["ev"]["score"] for r in llm]
    ref = [r["ev"]["baselines"]["self_swap"] for r in llm]
    control = max(r["ev"]["baselines"].get(c) or 0.0 for r in llm for c in CONTROLS)
    n_evals = [r["ev"]["n_eval"] for r in llm]
    out += ["### Summary", "",
            f"- Transfer (seed 0, {min(n_evals)} to {max(n_evals)} held-out test pairs per run) ranges from {pct(min(score))} to "
            f"{pct(max(score))} and self-swap from {pct(min(ref))} to {pct(max(ref))}; the highest control in any run is {pct(control)}."]
    scale = [r["ev"]["score"] - v for r in llm for k, v in r["ev"]["baselines"].items() if k.endswith("_scale")]
    scale_all = [r["seeds"][s]["summary"]["accuracy"]["transfer"] - v
                 for r in llm for s in sorted(r["seeds"])
                 for k, v in r["seeds"][s]["summary"]["accuracy"].items() if k.endswith("_scale")]
    if scale:
        extra = f"; across all {len(scale_all)} (run, seed) evaluations, {sum(d > 0 for d in scale_all)} of {len(scale_all)}" if len(scale_all) > len(scale) else ""
        out.append(f"- Scale: the published norm-ratio scale scores higher than least-squares (at layers selected for norm-ratio) "
                   f"in {sum(d > 0 for d in scale)} of {len(scale)} seed-0 runs (by {points(min(scale))} to {points(max(scale))} points{extra}).")
    fit = [r["ev"]["baselines"]["fit_all_facts"] - r["ev"]["score"] for r in llm if "fit_all_facts" in r["ev"]["baselines"]]
    fit_all = [r["seeds"][s]["summary"]["accuracy"]["fit_all_facts"] - r["seeds"][s]["summary"]["accuracy"]["transfer"]
               for r in llm for s in sorted(r["seeds"]) if "fit_all_facts" in r["seeds"][s]["summary"]["accuracy"]]
    if fit:
        n_joint_s0 = [r["card"]["calibration"]["n_samples"] for r in llm]
        n_all_s0 = [r["sm"]["n_train_all"] for r in llm]
        n_joint_all = [r["seeds"][s]["summary"]["n"]["train_calib"] for r in llm for s in r["seeds"] if r["seeds"][s]["summary"].get("n")]
        n_all_all = [r["seeds"][s]["summary"]["n"]["train_all"] for r in llm for s in r["seeds"] if r["seeds"][s]["summary"].get("n")]
        extra = f"; across all {len(fit_all)} (run, seed) evaluations, {sum(d > 0 for d in fit_all)} of {len(fit_all)}" if len(fit_all) > len(fit) else ""
        counts_note = (f" (jointly recalled training facts: {min(n_joint_s0):,}–{max(n_joint_s0):,} on seed 0, "
                       f"{min(n_joint_all):,}–{max(n_joint_all):,} across all {len(n_joint_all)} evals; "
                       f"all training facts: {min(n_all_s0):,}–{max(n_all_s0):,} on seed 0, "
                       f"{min(n_all_all):,}–{max(n_all_all):,} across all {len(n_all_all)} evals)")
        out.append(f"- Calibration facts: fitting on every training fact scores higher than fitting on the jointly recalled "
                   f"ones in {sum(d > 0 for d in fit)} of {len(fit)} seed-0 runs (by {points(min(fit))} to {points(max(fit))} points{extra}){counts_note}.")
    above = [r for r in llm if r["ev"]["score"] > r["ev"]["baselines"]["self_swap"]]
    out.append(f"- Transfer above self-swap: {len(above)} of {len(llm)} runs; in {sum(r['ev']['ci_95'][0] > r['ev']['baselines']['self_swap'] for r in above)} "
               "of them self-swap lies below the transfer confidence interval.")
    for r in above:
        per = [r["seeds"][s]["summary"]["accuracy"] for s in sorted(r["seeds"])]
        out.append(f"  - `{r['id']}`: on validation, self-swap at the selected recipient layer is "
                   f"{pct(r['sm']['val_self_swap_at_selected'])} against {pct(r['sm']['val_self_swap_best'])} at its best layer; "
                   f"transfer is above self-swap in {sum(a['transfer'] > a['self_swap'] for a in per)} of {len(per)} seeds.")
    if len(seeds) > 1:
        all_t = [r["seeds"][s]["summary"]["accuracy"]["transfer"] for r in llm for s in r["seeds"]]
        spread = [max(v) - min(v) for v in ([r["seeds"][s]["summary"]["accuracy"]["transfer"] for s in r["seeds"]] for r in llm)]
        picks = sum(len({(r["seeds"][s]["summary"]["l_donor"], r["seeds"][s]["summary"]["l_recip"]) for s in r["seeds"]}) > 1 for r in llm)
        out.append(f"- Seeds: across all {len(all_t)} evaluations transfer ranges from {pct(min(all_t))} to {pct(max(all_t))}; "
                   f"within a run transfer varies by {points(min(spread))} to {points(max(spread))} points, and "
                   f"the selected layer pair differs between seeds in {picks} of {len(llm)} runs.")
    miss = [r["sm"]["miss_recovery"] for r in llm if r["sm"].get("miss_recovery") is not None]
    if miss:
        miss_control = max(r["sm"].get(k) or 0.0 for r in llm for k in ("miss_recovery_shuffled_control", "miss_recovery_mean_key"))
        miss_all = [r["seeds"][s]["summary"]["miss_recovery"]["rate"]
                    for r in llm for s in r["seeds"] if isinstance(r["seeds"][s]["summary"].get("miss_recovery"), dict)]
        miss_ctrl_all = max((v or 0.0) for r in llm for s in r["seeds"]
                            if isinstance(r["seeds"][s]["summary"].get("miss_recovery"), dict)
                            for v in (r["seeds"][s]["summary"]["miss_recovery"].get("controls") or {}).values())
        all_note = (f" Across all {len(miss_all)} (run, seed) evaluations, miss recovery ranges from "
                    f"{pct(min(miss_all))} to {pct(max(miss_all))}; the highest control is {pct(miss_ctrl_all)}."
                    if len(miss_all) > len(miss) else "")
        out.append(f"- Misses: on seed 0, the mapped donor state recovers {pct(min(miss))} to {pct(max(miss))} of the facts the recipient "
                   f"misses; the highest control is {pct(miss_control)}.{all_note}")
    out += [f"- Layer selection: in {tied} of {len(llm)} runs more than one grid cell is within one standard error of the "
            f"selected one; {edge} of {len(llm)} selections sit on the edge of the searched range.",
            f"- Regime and layers: the within-1-SE layer ranges overlap on both sides in {sum(overlaps)} of {len(overlaps)} "
            "same-pair comparisons.",
            f"- Regime and transfer: {sum(significant)} of {len(significant)} same-pair comparisons differ at p < 0.05 "
            f"(exact McNemar, not corrected for multiple comparisons); in {sum(chat_higher)} of those {len(chat_higher)} the "
            "higher run is the instruct pair under the chat template.", ""]
    return out


def native(run: dict) -> tuple[str, float]:
    """The score the mapped setup is measured against: the model that owns the index being searched."""
    name = "old_native" if run["card"]["direction"] == "query_to_old_index" else "new_native"
    return name, run["ev"]["baselines"][name]


def embedding_sections(emb: list[dict]) -> list[str]:
    out = ["## 4. Embedding migration", "",
           "`query_to_old_index`: the index keeps the old model's vectors and queries from the new model are mapped into "
           "it. `doc_to_new_index`: the old document vectors are mapped into the new model's space and queries are "
           "encoded by the new model (which still requires rebuilding or updating the target index). Retention is nDCG@10 "
           "relative to the same retrieval done natively by the model that owns the searched space. Calibration draws "
           "either 5,000 out-of-domain general news texts (4,500 fit, 500 hold-out, encoded in the role the key is "
           "applied to—so query prefixes on query-to-old-index runs) or 1,000 documents sampled from the index itself "
           "(900 fit, 100 hold-out, encoded as documents by both models). No query and no relevance label is used to fit "
           "either key (out-of-domain calibration checks evaluation query strings only to strip exact text overlaps, with "
           "0 removed in these runs). Whether the published key adds the target mean is fixed by direction (without it "
           "for queries, with it for documents), and the other choice is reported next to it.", ""]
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
            n_fit = own["card"]["calibration"]["n_samples"]
            n_sampled = own["summary"]["n_calib"]
            n_docs = own["sm"]["n_docs"]
            rows.append([f"{donor} → {recip}", direction.replace("_", " "), dataset,
                         f"{pct(ret[0], 0)} ({ood['card']['calibration']['n_samples']} fit / {ood['summary']['n_calib']} sampled)",
                         f"{pct(ret[1], 0)} ({n_fit} fit / {n_sampled} sampled: {pct(n_fit / n_docs, 1)} fit, {pct(n_sampled / n_docs, 0)} sampled of index)"])
    out += ["### Out-of-domain text or a sample of the index", ""]
    out += table(["Mapped → target", "Direction", "Dataset", "Retention, out of domain", "Retention, own index sample"], rows)

    out += ["### Calibration size", "",
            "Test nDCG@10 of both variants when the key is fit on the first n calibration texts. The last row of each "
            "card is the published size.", ""]
    rows, agree, rule = [], [], []
    for r in emb:
        for point in r["learning_curve"]["points"]:
            ndcg, mrr = point["ndcg_at_10"], point["holdout_mrr"]
            agree.append(ndcg[max(VARIANTS, key=lambda v: mrr[v])] >= max(ndcg.values()))
            rule.append(ndcg[r["sm"]["selected_variant"]] >= max(ndcg.values()))
            rows.append([f"`{r['id']}`", str(point["n"]), num(ndcg["scaled_procrustes"]), num(ndcg["scaled_procrustes_no_mu_tgt"]),
                         VARIANTS[max(VARIANTS, key=lambda v: ndcg[v])]])
    out += table(["Card", "n", "With target mean", "Without target mean", "Better on test"], rows)

    seeds = sorted({s for r in emb for s in r["seeds"]})
    own_wins = []
    if len(seeds) > 1:
        out += ["### Across seeds", "",
                "Each seed draws its own calibration sample and hold-out; the test queries are the same. The published "
                "card is seed 0.", ""]
        rows = []
        for r in emb:
            ref_name = native(r)[0]
            per = [r["seeds"][s]["summary"]["metrics"] for s in sorted(r["seeds"])]
            rows.append([f"`{r['id']}`", str(len(per)), ", ".join(num(m[r["sm"]["selected_variant"]]["ndcg_at_10"]) for m in per),
                         ", ".join(pct(m[r["sm"]["selected_variant"]]["ndcg_at_10"] / m[ref_name]["ndcg_at_10"], 0) for m in per)])
        out += table(["Card", "Seeds", "nDCG@10", "Retention"], rows)
        for by_regime in groups.values():
            if {"out_of_domain", "in_domain_index_sample"} <= set(by_regime):
                ood, own = by_regime["out_of_domain"], by_regime["in_domain_index_sample"]
                for s in sorted(set(ood["seeds"]) & set(own["seeds"])):
                    scores = [r["seeds"][s]["summary"]["metrics"][r["sm"]["selected_variant"]]["ndcg_at_10"] for r in (own, ood)]
                    own_wins.append(scores[0] > scores[1])

    out += ["### Summary", ""]
    q_counts = sorted({(r["ev"]["dataset_id"], r["ev"]["n_eval"]) for r in emb})
    shuf_scores = [r["ev"]["baselines"]["shuffled_control"] for r in emb]
    out.append(f"- Evaluation queries: {', '.join(f'{ds} ({n})' for ds, n in q_counts)}; shuffled-control nDCG@10 ranges from "
               f"{num(min(shuf_scores))} to {num(max(shuf_scores))}.")
    if gains:
        diffs = [g[1] - g[0] for g in gains]
        out.append(f"- Seed-0 retention with out-of-domain calibration (4,500 fit / 5,000 sampled) ranges from "
                   f"{pct(min(g[0] for g in gains), 0)} to {pct(max(g[0] for g in gains), 0)}; with own-index calibration "
                   f"(900 fit / 1,000 sampled), from {pct(min(g[1] for g in gains), 0)} to {pct(max(g[1] for g in gains), 0)} "
                   f"(a gain of {points(min(diffs))} to {points(max(diffs))} percentage points). Own-index retains more in "
                   f"{sum(g[1] > g[0] for g in gains)} of {len(gains)} configurations.")
        matched_500 = []
        for by_regime in groups.values():
            if {"out_of_domain", "in_domain_index_sample"} <= set(by_regime):
                ood, own = by_regime["out_of_domain"], by_regime["in_domain_index_sample"]
                p_ood = next((p for p in ood["learning_curve"]["points"] if p["n"] == 500), None)
                p_own = next((p for p in own["learning_curve"]["points"] if p["n"] == 500), None)
                if p_ood and p_own:
                    matched_500.append(p_own["ndcg_at_10"][own["sm"]["selected_variant"]] > p_ood["ndcg_at_10"][ood["sm"]["selected_variant"]])
        if matched_500:
            out.append(f"- At matched n = 500 fit texts (seed 0), own-index calibration still scores higher than out-of-domain in "
                       f"{sum(matched_500)} of {len(matched_500)} configurations.")
        own_100 = []
        for r in emb:
            if r["card"]["regime"] == "in_domain_index_sample":
                p100 = next((p for p in r["learning_curve"]["points"] if p["n"] == 100), None)
                if p100:
                    own_100.append(p100["ndcg_at_10"][r["sm"]["selected_variant"]] / native(r)[1])
        if own_100:
            out.append(f"- At n = 100 own-index documents only (seed 0, zero queries in fit), retention ranges from "
                       f"{pct(min(own_100))} to {pct(max(own_100))} ({pct(min(own_100), 0)} to {pct(max(own_100), 0)}).")
    if own_wins:
        all_own_ret = [r["seeds"][s]["summary"]["metrics"][r["sm"]["selected_variant"]]["ndcg_at_10"] / r["seeds"][s]["summary"]["metrics"][native(r)[0]]["ndcg_at_10"]
                       for r in emb if r["card"]["regime"] == "in_domain_index_sample" for s in r["seeds"]]
        all_ood_ret = [r["seeds"][s]["summary"]["metrics"][r["sm"]["selected_variant"]]["ndcg_at_10"] / r["seeds"][s]["summary"]["metrics"][native(r)[0]]["ndcg_at_10"]
                       for r in emb if r["card"]["regime"] == "out_of_domain" for s in r["seeds"]]
        out.append(f"- Across all 3 calibration draws (same test queries), own-index calibration scores higher than out-of-domain "
                   f"in {sum(own_wins)} of {len(own_wins)} cases (own-index retention {pct(min(all_own_ret), 0)} to "
                   f"{pct(max(all_own_ret), 0)}; out-of-domain {pct(min(all_ood_ret), 0)} to {pct(max(all_ood_ret), 0)}).")
    all_rule, all_agree = [], []
    for r in emb:
        for s in sorted(r["seeds"]):
            lc = r["seeds"][s]["summary"].get("learning_curve") or []
            pts = lc.get("points", []) if isinstance(lc, dict) else lc
            for point in pts:
                ndcg, mrr = point["ndcg_at_10"], point["holdout_mrr"]
                all_agree.append(ndcg[max(VARIANTS, key=lambda v: mrr[v])] >= max(ndcg.values()))
                all_rule.append(ndcg[r["sm"]["selected_variant"]] >= max(ndcg.values()))
    all_seed_note = (f" Across all 3 seeds, the direction rule is right at {sum(all_rule)} of {len(all_rule)} "
                     f"(card, size, seed) points versus {sum(all_agree)} of {len(all_agree)} for hold-out reciprocal rank."
                     if len(all_rule) > len(rule) else "")
    out.append(f"- On seed 0, the fixed direction rule publishes the better test-query variant at {sum(rule)} of {len(rule)} "
               f"(card, size) points; label-free hold-out reciprocal rank picks right at {sum(agree)} of {len(agree)} "
               f"(wrong at {len(agree) - sum(agree)} of {len(agree)}), which is why it is not used.{all_seed_note}")
    flips = []
    for r in emb:
        if r["card"]["regime"] == "in_domain_index_sample" and r["card"]["direction"] == "query_to_old_index":
            per = [r["seeds"][s]["summary"]["metrics"] for s in sorted(r["seeds"])]
            wins_with = sum(m["scaled_procrustes"]["ndcg_at_10"] > m["scaled_procrustes_no_mu_tgt"]["ndcg_at_10"] for m in per)
            if wins_with > 0:
                flips.append(f"`{r['id']}` ({wins_with}/{len(per)} seeds)")
    if flips:
        out.append(f"- Own-index query runs where keeping the target mean beat dropping it at n = 900: {', '.join(flips)}.")
    out.append("")
    return out


def render(registry: Path) -> str:
    runs = load(registry)
    llm = [r for r in runs if r["card"]["track"] == "llm"]
    emb = [r for r in runs if r["card"]["track"] == "embeddings"]
    commits = sorted({r["ev"].get("evaluator_commit") or "unknown" for r in runs})
    n_seeds = sorted({len(r["seeds"]) for r in runs})
    seeds = f"{n_seeds[0]} seed{'s' if n_seeds[0] > 1 else ''} each" if len(n_seeds) == 1 else f"{n_seeds[0]} to {n_seeds[-1]} seeds each"
    out = ["# Findings", "",
           "Generated by `scripts/analyze_runs.py` from `registry/cards/` and `registry/evidence/` (`summary.json`, "
           "`layer_grid.json`, `learning_curve.json`, and per-example logs). Do not edit this file: change the data or "
           "the script and regenerate it. `platoskey reproduce` repeats a card's held-out evaluation from scratch when "
           "its weights are present.", "",
           f"{len(llm)} LLM runs and {len(emb)} embedding runs, {seeds}, 2B-class and smaller open models "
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
