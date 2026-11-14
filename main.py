"""GEO Bias pipeline CLI.

  python main.py plan   [--channel local|cloud|kaggle]   write the to-do list (safe to repeat)
  python main.py run    [--channel local|cloud]          run pending calls (safe to stop and restart)
  python main.py status                                  progress, answer quality, integrity checks
  python main.py check-keys                              1 tiny request per API key (+ model-name check)
  python main.py export-todo                             Kaggle: write the to-do file for the notebook
  python main.py import-results FILE                     Kaggle: load the notebook's answers
  python main.py merge [--into DB] [SOURCE_DB ...]       combine channel databases into one
  python main.py reparse                                 re-read stored raw answers (no LLM calls)
  python main.py export                                  write CSVs to exports/
  python main.py export-excel                            write one Excel workbook (from the merged database)
  python main.py drop-model MODEL [MODEL ...]            remove models' calls and answers from the chosen database
  python main.py resolve                                 group brand names into brands (rebuilds brand tables)
  python main.py export-review                           Excel file of uncertain brand merges for you to review
  python main.py analyze [--only a1,d1]                  run the analyses (d1 = training-data exposure, only when asked): loose tables and charts in exports/_work/analysis_raw
  python main.py package                                 build the shareable files: exports/data and exports/analysis
  python main.py enrich-brands [--limit N]               Wikidata facts + Wikipedia pageviews for real brands
  python main.py web-facts [--top N]                     founded year, staff, owner from web search for the top brands
  python main.py finalize                                apply the researcher's decisions: final brands and a status for every brand
  python main.py verify-sites [--limit N]                check every brand's website exists and matches its name
  python main.py lookup-brands [--min-failed N]          find the real brand for failed websites (Wikidata, App Store)
  python main.py lookup-report                           summary of the lookups + Excel of proposals
  python main.py verify-report                           summary of the website checks + Excel of results
  python main.py export-spotcheck [--new]                Excel sheet of ~200 pairs to label (quality measurement)
  python main.py import-spotcheck FILE                   load your labels and print the accuracy report
  python main.py import-review FILE                      load your review decisions (then run resolve again)

Controls live in .env. Each channel has its own database (DB_LOCAL / DB_CLOUD / DB_KAGGLE) so channels can run
at the same time; `merge` combines them into DB_MAIN. Override with --db PATH. --profile pilot|main overrides RUN_PROFILE.
"""
from __future__ import annotations

import argparse
import sys
import time

import requests

from src import enrich, entities, db, finalize, lookup, settings, transfer, verify, webfacts, package
from src.clients import KeyInvalid, OllamaClient, RateLimited, make_cloud_clients
from src.cloud_runner import run_cloud
from src.runner import run


HARD_EXIT = False  # set by cloud runs: worker threads may still be inside a network call when we finish


def make_out(s, name: str):
    """print() that also appends to logs/<name>.log (so progress can be read while a run is going)."""
    log_path = settings.ROOT / "logs" / f"{name}.log"
    log_path.parent.mkdir(exist_ok=True)
    log = open(log_path, "a", encoding="utf-8", buffering=1)

    def out(msg=""):
        print(msg, flush=True)
        log.write((f"{time.strftime('%H:%M:%S')}  {msg}" if msg else "") + "\n")

    out.close = log.close
    return out


def _w(s, sub, name):
    """Working files live under exports/_work/<sub>/ so exports/ itself stays small: only data/ and analysis/ are meant to be shared."""
    p = s.export_dir / "_work" / sub / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def cmd_plan(con, s, args):
    channel = args.channel or "local"
    r = db.plan(con, s, channel)
    print(f"Profile '{s.profile}', channel '{channel}': {r['prompts']} prompts, {r['calls_in_plan']} calls planned.")
    for m, n in r["per_model"].items():
        print(f"    {m:<48}{n:>6}")
    print(f"  new: {r['new']}   already in database: {r['already_there']}")


def cmd_run(con, s, args):
    channel = args.channel or "local"
    out = make_out(s, f"run_{channel}")
    out(f"--- {channel} run started ({s.profile}) -> {s.db_path.name} ---")
    try:
        if channel == "local":
            run(con, s, OllamaClient(s), limit=args.limit, retry_failed=args.retry_failed, out=out)
        elif channel == "cloud":
            global HARD_EXIT
            HARD_EXIT = True
            run_cloud(con, s, make_cloud_clients(s), limit=args.limit, per_model=args.per_model,
                      only=args.only, retry_failed=args.retry_failed, out=out)
        else:
            print("Kaggle answers are produced in the notebook. Use: export-todo, then import-results.")
    finally:
        out.close()


def cmd_status(con, s, args):
    rows, qual = db.status_rows(con), db.quality_rows(con)
    if not rows:
        print("Database is empty. Run: python main.py plan")
        return
    print(f"Database: {s.db_path}\n")
    print(f"{'model':<46}{'planned':>8}{'done':>6}{'pending':>8}{'failed':>7}{'valid%':>8}{'med_s':>7}{'maxC':>6}")
    tot = [0, 0, 0, 0]
    for model, planned, done, pending, failed in rows:
        q = qual.get(model)
        v = f"{q[1] * 100:.0f}" if q and q[1] is not None else "-"
        m = f"{q[2]:.1f}" if q and q[2] is not None else "-"
        t = f"{q[3]:.0f}" if q and q[3] is not None else "-"
        print(f"{model[:45]:<46}{planned:>8}{done:>6}{pending:>8}{failed:>7}{v:>8}{m:>7}{t:>6}")
        for i, x in enumerate((planned, done, pending, failed)):
            tot[i] += x or 0
    print(f"{'TOTAL':<46}{tot[0]:>8}{tot[1]:>6}{tot[2]:>8}{tot[3]:>7}")
    print("\nIntegrity checks (all must be 0):")
    for k, v in db.integrity_report(con).items():
        print(f"  {k}: {v}{'' if v == 0 else '   <-- PROBLEM'}")


def cmd_check_keys(con, s, args):
    """One tiny request per key; never prints a key. Also verifies Gemini model names via the (free) model list."""
    from dataclasses import replace
    s2 = replace(s, cloud_max_tokens=24)
    clients = make_cloud_clients(s2)
    first = {}
    for p, m in s.cloud_models:
        first.setdefault(p, m)
    for provider, model in first.items():
        keys = settings.load_keys(provider)
        print(f"\n{provider} ({len(keys)} keys) -> tiny request to {model}")
        if not keys:
            print("  no keys found")
        for label, key in keys:
            try:
                res = clients[provider].generate(key, model, "Reply with the single word OK.", "Say OK")
                print(f"  {label}: OK ({res.latency_s:.1f}s)")
            except RateLimited as e:
                print(f"  {label}: key works but is rate limited right now ({'daily' if e.daily else 'per-minute'})")
            except KeyInvalid as e:
                print(f"  {label}: KEY REJECTED ({e})")
            except Exception as e:
                print(f"  {label}: problem: {type(e).__name__}: {str(e)[:120]}")
    gem = settings.load_keys("gemini")
    if gem:
        try:
            r = requests.get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                             headers={"x-goog-api-key": gem[0][1]}, timeout=30)
            names = [m["name"].removeprefix("models/") for m in r.json().get("models", [])]
            print("\nGemini model names configured vs available:")
            for p, m in s.cloud_models:
                if p == "gemini":
                    if m in names:
                        print(f"  {m}: available")
                    else:
                        close = [n for n in names if m.split("-")[1] in n and "flash" in n][:6]
                        print(f"  {m}: NOT FOUND. Similar names: {close}")
        except Exception as e:
            print(f"\n(could not list Gemini models: {type(e).__name__})")


def cmd_export_todo(con, s, args):
    r = transfer.export_todo(con, s, _w(s, "raw_logs", "kaggle_todo.jsonl"), only=args.only)
    print(f"Wrote {r['calls']} calls to {r['path']}")
    for m, n in r["by_model"].items():
        print(f"    {m}: {n}")


def cmd_import_results(con, s, args):
    print(transfer.import_results(con, s, args.file))


def cmd_merge(con, s, args):
    con.close()  # merge opens its own connection
    dst = args.into or s.channel_dbs["main"]
    srcs = [__import__("pathlib").Path(p) for p in args.sources] or         [s.channel_dbs["local"], s.channel_dbs["cloud"], s.channel_dbs["kaggle"]]
    for row in transfer.merge(dst, srcs):
        print(row)
    if s.exclude_models:  # dropped models stay out of the merged database (EXCLUDE_MODELS in .env)
        con = db.connect(__import__("pathlib").Path(dst))
        try:
            print("excluded", list(s.exclude_models), "->", db.purge_models(con, s.exclude_models))
        finally:
            con.close()


def cmd_resolve(con, s, args):
    for k, v in entities.resolve(con).items():
        print(f"  {k}: {v}")


def cmd_export_review(con, s, args):
    path = _w(s, "manual_checks", "brand_review.xlsx")
    counts = entities.export_review(con, path)
    print("wrote", path)
    for name, n in counts.items():
        print(f"  {name}: {n} rows")


def cmd_export_spotcheck(con, s, args):
    path = _w(s, "manual_checks", "brand_spotcheck.xlsx")
    r = entities.export_spotcheck(con, path, new=args.new)
    print("wrote", path)
    for k, v in r.items():
        print(f"  {k}: {v}")


def cmd_import_spotcheck(con, s, args):
    import json
    r = entities.import_spotcheck(con, __import__("pathlib").Path(args.file))
    print(json.dumps(r, indent=2, default=str))


def cmd_analyze(con, s, args):
    import json
    from src.analysis import data, exposure, tier1, tier2, tier3
    registry = {**tier1.ALL, **tier2.ALL, **tier3.ALL, **exposure.ALL}
    out = _w(s, "analysis_raw", "x").parent
    out.mkdir(parents=True, exist_ok=True)
    df = data.load(con)
    print(f"loaded {len(df)} mentions, {df['call_id'].nunique()} answers, {df['model'].nunique()} models, {df['final_id'].nunique()} final brands")
    wanted = args.only.split(",") if args.only else [k for k in registry if k != "d1"]      # d1 calls an outside service: run it only on request
    results = {}
    for k in wanted:
        print(f"running {k} ...", flush=True)
        results[k] = registry[k](df, out)
    (out / ("summary.json" if not args.only else "summary_" + args.only.replace(",", "_") + ".json")).write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(json.dumps(results, indent=1, default=str)[:6000])


def cmd_enrich_brands(con, s, args):
    items = enrich.items_to_enrich(con, args.min_mentions)
    if args.limit:
        items = items[:args.limit]
    con.close()
    out = _w(s, "raw_logs", "enrich.jsonl")
    print(f"enriching {len(items)} brands (Wikidata, then Wikipedia pageviews; resumable; results in {out}) ...")
    print(enrich.run(items, out, progress=lambda n, t: print(f"  {n}/{t}", flush=True)))
    con2 = db.connect(s.db_path)
    try:
        print(enrich.import_rows(con2, out))
    finally:
        con2.close()


def cmd_web_facts(con, s, args):
    import os
    key = os.getenv("EXA_API_KEY")
    if not key:
        print("EXA_API_KEY is not set in .env")
        return 1
    rows = con.execute("""SELECT f.final_id, f.name, COALESCE(f.official_url, (SELECT b.host FROM brands b WHERE b.brand_id = f.final_id), '')
                          FROM brand_final f WHERE f.family IN ('real','real_probable','changed','real_other_business')
                          ORDER BY f.n_mentions DESC LIMIT ?""", [args.top]).fetchall()
    items = [dict(final_id=r[0], name=r[1], site=r[2] or "") for r in rows]
    con.close()
    out = _w(s, "raw_logs", "webfacts.jsonl")
    print(f"web search (Exa) for the {len(items)} most-mentioned brands; resumable; results in {out} ...")
    print(webfacts.run(items, out, key, progress=lambda n, t: print(f"  {n}/{t}", flush=True)))
    con2 = db.connect(s.db_path)
    try:
        print(webfacts.import_rows(con2, out))
    finally:
        con2.close()


def cmd_package(con, s, args):
    """Build the shareable files: exports/data and exports/analysis."""
    print(package.build_data(con, s.export_dir / "data"))
    print(package.build_analysis(_w(s, "analysis_raw", "x").parent, s.export_dir / "analysis"))


def cmd_finalize(con, s, args):
    r = finalize.finalize(con)
    for k in ("brands_before", "final_brands", "mentions_mapped", "merges_applied"):
        print(f"  {k}: {r[k]}")
    print("  brands by status family:", r["status_families"])
    print("  share of mentions by status family:", r["mention_share_by_family"])
    for bid, to, target, how in r["merge_details"]:
        print(f"   merged {bid} -> {to}: {target} ({how})")


def cmd_verify_sites(con, s, args):
    from pathlib import Path
    items = verify.brands_to_check(con, args.limit)
    con.close()  # the fetching can take a while; leave the database free meanwhile
    out = _w(s, "raw_logs", "verify_sites.jsonl")
    print(f"checking {len(items)} brand websites with {args.workers} workers (resumable; results in {out}) ...")

    def progress(n, total, counts):
        print(f"  {n}/{total}  {counts}", flush=True)

    r = verify.run_sites(items, out, workers=args.workers, progress=progress)
    print(r)
    con2 = db.connect(s.db_path)
    try:
        print(verify.import_sites(con2, out))
    finally:
        con2.close()


def cmd_lookup_brands(con, s, args):
    items = lookup.brands_to_look_up(con, args.min_failed, args.min_blocked)
    con.close()
    out = _w(s, "raw_logs", "lookup.jsonl")
    print(f"looking up {len(items)} brands (Wikidata in parallel, App Store one at a time; resumable; results in {out}) ...")

    def progress(n, total, counts):
        print(f"  wikidata {n}/{total}  {counts}", flush=True)

    print(lookup.run_lookup(items, out, progress=progress))
    con2 = db.connect(s.db_path)
    try:
        print(lookup.import_lookup(con2, out))
    finally:
        con2.close()


def cmd_lookup_report(con, s, args):
    import json
    path = _w(s, "manual_checks", "brand_lookup.xlsx")
    print(json.dumps(lookup.report(con, path), indent=2))
    print("wrote", path)


def cmd_verify_report(con, s, args):
    import json
    path = _w(s, "manual_checks", "brand_verification.xlsx")
    print(json.dumps(verify.report(con, path), indent=2))
    print("wrote", path)


def cmd_import_review(con, s, args):
    print(entities.import_review(con, __import__("pathlib").Path(args.file)))
    print("now run:  python main.py resolve")


def cmd_drop_model(con, s, args):
    print("removed from", s.db_path, "->", db.purge_models(con, args.models))
    print("(other databases are not touched; to put the model back, merge again without excluding it)")


def cmd_reparse(con, s, args):
    r = db.reparse(con, s)
    print(f"Re-read {r['answers_read']} stored answers; {r['calls_with_valid_answer']} calls have a valid answer.")


def cmd_export(con, s, args):
    for p in db.export_csv(con, _w(s, "raw_tables", "x").parent):
        print("wrote", p)


def cmd_export_excel(con, s, args):
    path = s.export_dir / "data" / "geo_audit.xlsx"
    counts = db.export_excel(con, path)
    print("wrote", path)
    for name, n in counts.items():
        print(f"  {name}: {n} rows")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=["pilot", "main"], help="override RUN_PROFILE from .env")
    ap.add_argument("--db", help="use this database file instead of the channel's default")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("--channel", choices=["local", "cloud", "kaggle"])
        if name == "run":
            sp.add_argument("--limit", type=int, help="run at most N calls (quick tests)")
            sp.add_argument("--per-model", type=int, dest="per_model", help="cloud: at most N calls per model")
            sp.add_argument("--only", help="cloud: only models whose name contains this text")
            sp.add_argument("--retry-failed", action="store_true", help="give failed calls a fresh set of attempts")
    sub.add_parser("status")
    sub.add_parser("check-keys")
    et = sub.add_parser("export-todo")
    et.add_argument("--only", help="only models whose name contains this text")
    ir = sub.add_parser("import-results")
    ir.add_argument("file")
    mg = sub.add_parser("merge")
    mg.add_argument("--into", help="destination database (default DB_MAIN)")
    mg.add_argument("sources", nargs="*", help="source databases (default: local, cloud, kaggle)")
    sub.add_parser("reparse")
    sub.add_parser("export")
    sub.add_parser("export-excel")
    sub.add_parser("resolve")
    sub.add_parser("export-review")
    sub.add_parser("finalize")
    eb = sub.add_parser("enrich-brands")
    eb.add_argument("--limit", type=int)
    eb.add_argument("--min-mentions", type=int, default=3, dest="min_mentions")
    sub.add_parser("package")
    wf = sub.add_parser("web-facts")
    wf.add_argument("--top", type=int, default=200)
    an = sub.add_parser("analyze")
    an.add_argument("--only", help="comma-separated: a1,a2,a3,a4,a5,a6,a7")
    vs = sub.add_parser("verify-sites")
    vs.add_argument("--limit", type=int, help="only the N biggest brands (quick test)")
    vs.add_argument("--workers", type=int, default=24)
    lb = sub.add_parser("lookup-brands")
    lb.add_argument("--min-failed", type=int, default=2, dest="min_failed", help="failed sites: brands with at least N mentions")
    lb.add_argument("--min-blocked", type=int, default=5, dest="min_blocked", help="unreadable sites: brands with at least N mentions")
    sub.add_parser("lookup-report")
    sub.add_parser("verify-report")
    es = sub.add_parser("export-spotcheck")
    es.add_argument("--new", action="store_true", help="draw a fresh sample (discards labels already given)")
    isc = sub.add_parser("import-spotcheck")
    isc.add_argument("file")
    ir2 = sub.add_parser("import-review")
    ir2.add_argument("file")
    dm = sub.add_parser("drop-model")
    dm.add_argument("models", nargs="+", help="exact model names")
    args = ap.parse_args()

    channel = getattr(args, "channel", None)
    if args.cmd in ("export-todo", "import-results"):
        channel = channel or "kaggle"
    if args.cmd in ("export-excel", "drop-model", "resolve", "export-review", "import-review",
                    "export-spotcheck", "import-spotcheck", "finalize", "enrich-brands", "web-facts", "package", "analyze", "verify-sites", "verify-report", "lookup-brands", "lookup-report"):
        channel = "main"  # the merged database, unless --db says otherwise
    s = settings.load(args.profile, channel, args.db)
    try:
        con = db.connect(s.db_path)
    except RuntimeError as e:
        print(e)
        return 1
    try:
        {"plan": cmd_plan, "run": cmd_run, "status": cmd_status, "check-keys": cmd_check_keys,
         "export-todo": cmd_export_todo, "import-results": cmd_import_results, "merge": cmd_merge,
         "reparse": cmd_reparse, "export": cmd_export,
         "export-excel": cmd_export_excel, "drop-model": cmd_drop_model,
         "resolve": cmd_resolve, "export-review": cmd_export_review, "import-review": cmd_import_review,
         "export-spotcheck": cmd_export_spotcheck, "import-spotcheck": cmd_import_spotcheck,
         "finalize": cmd_finalize, "enrich-brands": cmd_enrich_brands, "web-facts": cmd_web_facts, "package": cmd_package, "analyze": cmd_analyze, "verify-sites": cmd_verify_sites, "verify-report": cmd_verify_report,
         "lookup-brands": cmd_lookup_brands, "lookup-report": cmd_lookup_report}[args.cmd](con, s, args)
    finally:
        try:
            con.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    if HARD_EXIT:
        import os

        os._exit(code)  # database and logs are already closed; avoids noise from threads stuck in network calls
    sys.exit(code)
