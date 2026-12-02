# platoskey: notes for coding agents

Project instructions. They add to the global agent instructions and win on conflict.

## Layout

- `packages/platoskey/`: Python package and CLI (fit, verify, pull, push, reproduce, the two eval harnesses).
- `spec/`: Key Card v0 schema and specification. The schema is duplicated in `packages/platoskey/src/platoskey/schemas/` (a test compares them) and mirrored by hand in `web/functions/api/v1/_lib/validate.ts`. Change all three together.
- `registry/cards/`: cards. `registry/evidence/<card id>/`: per-example logs behind each verified card. `registry/index.json`: built, never edited.
- `scripts/`: `run_day1_benchmarks.sh`, `publish_registry.py`, `analyze_runs.py`.
- `web/`: static site and `/api/v1` (Cloudflare Pages Functions), `supabase/`: database.
- `artifacts/`: git-ignored run outputs and caches.

## Verify before saying a change is done

```bash
source .venv/bin/activate
pytest packages/platoskey/tests            # about 4 s; no model downloads
cd web && npm test && npm run build && npm run check:ui   # check:ui needs Chrome
```

After touching cards, evidence or the analysis script:

```bash
python scripts/analyze_runs.py             # rewrites docs/FINDINGS.md
platoskey build-index --cards-dir registry/cards --out registry/index.json --require-weights
git grep -n "/Users/" -- registry docs README.md   # must print nothing
```

## Rules that have bitten before

- **Numbers come from the script.** Any figure in `README.md`, the site copy or a launch draft must appear in `docs/FINDINGS.md`, which only `scripts/analyze_runs.py` writes. Do not type results by hand.
- **Do not state a layer finding from an argmax.** `layers_within_1se` and `selected_layer_on_grid_edge` exist because a validation maximum over a grid is not an optimum. Read section 2 of the findings first.
- **A reference is not a baseline to beat.** `self_swap`, `old_native` and `new_native` are the same operation without a cross-model map (`web/shared/card.ts`: `referenceScore`). Report a key as a share of its reference, next to its highest control. The reference is measured, not a ceiling: transfer is above self-swap in some runs (see the summary of section 3 of the findings).
- **Selection never touches test data.** Layers are chosen on the validation split; the embedding key's target-mean variant is fixed by direction (without it for queries, with it for documents).
- **Re-running benchmarks.** Commit the harness first, then run `scripts/run_day1_benchmarks.sh` from a clean checkout or worktree of that commit with `PLATOSKEY_OUT=<repo>`, so `evaluator_commit` names the code that ran and edits made meanwhile cannot leak in. Then `python scripts/publish_registry.py --runs <runs dir> && python scripts/analyze_runs.py`. About an hour per seed on an M5 Max with the models cached; the default is three seeds, `SEEDS=0` runs only the published one. The script skips cards that already exist, so a failed run can be repeated alone.
- **Community cards quote sources.** Check every number against the linked source before changing one; if the source cannot be read, leave the card and say so.
- **Copy boxes on the site** may contain only text built in `web/shared/card.ts` from the slug and validated integers. `npm run check:ui` enforces it.
- **Nothing here is published without approval:** no `git push`, no deploy, no posts. Drafts only.
