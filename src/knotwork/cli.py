"""`knot` command-line interface (SPEC.md section 9 is the normative contract).

Every subcommand validates its options here, then dispatches to an implementation function
named in DISPATCH_TARGETS. Implementations are built phase by phase (TASKS.md); until a target
module exists the command exits with code 3 and names the task that implements it.

Exit codes: 0 ok | 1 verification/gate failure | 2 usage error | 3 not yet implemented |
            4 safety refusal (budget / checkpoint / API key / network policy)
"""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import click

from knotwork import __version__

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_IMPLEMENTED, EXIT_SAFETY = 0, 1, 2, 3, 4

#: command -> (module:function, phase, task id in TASKS.md)
DISPATCH_TARGETS: dict[str, tuple[str, str, str]] = {
    "generate": ("knotwork.pipeline.generate:run_generate", "2", "2.9"),
    "verify": ("knotwork.pipeline.verify:run_verify", "3", "3.8"),
    "mutate": ("knotwork.pipeline.mutate:run_mutate", "2", "2.11"),
    "probe": ("knotwork.probes.run:run_probes", "3", "3.4"),
    "diversity": ("knotwork.diversity:run_diversity", "3", "3.5"),
    "export": ("knotwork.export.run:run_export", "4", "4.3"),
    "bench": ("knotwork.bench.run:run_bench", "5", "5.5"),
    "selftest": ("knotwork.pipeline.selftest:run_selftest", "3", "3.7"),
    "report": ("knotwork.report.build:run_report", "6", "6.3"),
    "new-plugin": ("knotwork.scaffold.new_plugin:run_new_plugin", "4", "4.4"),
}

PLUGINS = ("tangle", "gauge", "panel", "rack_patch", "meterboard", "pcb")
FAULTS = tuple(f"M{i}" for i in range(1, 17)) + ("all",)  # FaultCode M1-M16
CHECKPOINT_DIR = Path(".checkpoints")


class PhaseNotImplemented(click.ClickException):
    exit_code = EXIT_NOT_IMPLEMENTED

    def __init__(self, command: str) -> None:
        target, phase, task = DISPATCH_TARGETS[command]
        super().__init__(
            f"E_NOT_IMPLEMENTED: `knot {command}` -> {target} is built in Phase {phase}, "
            f"task {task} (see TASKS.md)."
        )


class SafetyRefusal(click.ClickException):
    exit_code = EXIT_SAFETY


def _dispatch(command: str, **kwargs: Any) -> None:
    target = DISPATCH_TARGETS[command][0]
    mod_name, func_name = target.split(":")
    try:
        module = importlib.import_module(mod_name)
    except ModuleNotFoundError as exc:
        if exc.name and (mod_name == exc.name or mod_name.startswith(exc.name + ".")):
            raise PhaseNotImplemented(command) from None
        raise
    func = getattr(module, func_name, None)
    if func is None:
        raise PhaseNotImplemented(command)
    rc = func(**kwargs)
    sys.exit(int(rc or 0))


def _set_network(policy: str) -> None:
    """Process-wide network policy read by knotwork.net (deny | beacon | openrouter | custom)."""
    os.environ["KNOTWORK_NETWORK"] = policy


def _set_custom_network(base_url: str) -> None:
    """Allow exactly the host of a validated custom OpenAI-compatible base URL (in the public demo
    the SSRF guard's stricter policy applies)."""
    from knotwork.arena.client import EndpointError, custom_endpoint

    try:
        endpoint = custom_endpoint(base_url)
    except EndpointError as exc:
        raise click.UsageError(f"invalid --base-url / base_url: {exc}") from None
    os.environ["KNOTWORK_NETWORK"] = "custom"
    os.environ["KNOTWORK_CUSTOM_HOST"] = endpoint.host


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    if not path.is_file():
        raise click.UsageError(f"config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise click.UsageError(f"config {path} must be a YAML mapping")
    return data


def guard_live(live: bool, budget_usd: float | None, models: Path, dry_run: bool) -> None:
    """Triple lock for paid calls: --live + --budget-usd <= hard cap + human checkpoint file."""
    if not live:
        _set_network("deny")
        return
    if budget_usd is None:
        raise SafetyRefusal("E_BUDGET_REQUIRED: --live requires --budget-usd <cap>.")
    if budget_usd <= 0:
        raise SafetyRefusal("E_BUDGET_INVALID: --budget-usd must be > 0.")
    cap = float(_load_yaml(models).get("budget", {}).get("hard_cap_usd", 0.0))
    if budget_usd > cap:
        raise SafetyRefusal(
            f"E_BUDGET_OVER_CAP: --budget-usd {budget_usd:.2f} exceeds hard_cap_usd {cap:.2f} "
            f"in {models}."
        )
    if dry_run:
        _set_network("deny")
        return
    if not (CHECKPOINT_DIR / "CP2_APPROVED").is_file():
        raise SafetyRefusal(
            "E_CHECKPOINT_REQUIRED: live benchmark needs human approval file "
            ".checkpoints/CP2_APPROVED ([HUMAN-CHECKPOINT-2])."
        )
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SafetyRefusal("E_API_KEY_MISSING: set OPENROUTER_API_KEY for --live.")
    _set_network("openrouter")


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="knot")
def cli() -> None:
    """Knotwork proof-carrying visual task factory. Offline by default; zero API keys needed."""
    os.environ.setdefault("KNOTWORK_NETWORK", "deny")


@cli.command()
@click.option("--plugin", type=click.Choice(PLUGINS), required=True)
@click.option("--n", "n", type=click.IntRange(min=1), required=True, help="Certified base items.")
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--seed", type=click.IntRange(min=0), default=None, help="Offline beacon counter.")
@click.option("--beacon", type=click.Choice(["offline", "drand", "nist"]), default="offline")
@click.option(
    "--profile",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=Path("configs/default_profile.yaml"),
)
@click.option("--split", type=click.Choice(["dev", "test", "sealed", "ood"]), default="dev")
@click.option("--twins/--no-twins", default=True, help="Emit causal + nuisance twins.")
@click.option("--families", type=str, default=None, help="Comma list; default = profile mix.")
@click.option("--workers", type=click.IntRange(min=0), default=1, help="0 = cpu_count - 1.")
@click.option(
    "--holdout-family", multiple=True, help="Family held out for the ood split (repeatable)."
)
@click.option(
    "--holdout-param", multiple=True, help="Held-out parameter, e.g. strands=9:10 (repeatable)."
)
@click.option("--shard-size", type=click.IntRange(min=0), default=0, help="Slots per bundle shard.")
@click.option("--reasoning-load", type=click.FloatRange(0, 1), default=None)
@click.option("--visual-stress", type=click.FloatRange(0, 1), default=None)
@click.option("--occlusion-level", type=click.FloatRange(0, 1), default=None)
@click.option("--color-regime", type=click.Choice(["unique", "partial", "mono"]), default=None)
def generate(
    plugin: str,
    n: int,
    out: Path,
    seed: int | None,
    beacon: str,
    profile: Path,
    split: str,
    twins: bool,
    families: str | None,
    workers: int,
    holdout_family: tuple[str, ...],
    holdout_param: tuple[str, ...],
    shard_size: int,
    reasoning_load: float | None,
    visual_stress: float | None,
    occlusion_level: float | None,
    color_regime: str | None,
) -> None:
    """Generate certified (image, question, answer, evidence) bundles."""
    if beacon != "offline" and seed is not None:
        raise click.UsageError("--seed is only valid with --beacon offline.")
    _set_network("deny" if beacon == "offline" else "beacon")
    fams = [f.strip() for f in families.split(",") if f.strip()] if families else None
    if split == "ood" and not (holdout_family or holdout_param):
        raise click.UsageError("--split ood needs --holdout-family and/or --holdout-param.")
    dials = {"reasoning_load": reasoning_load, "visual_stress": visual_stress,
             "occlusion_level": occlusion_level, "color_regime": color_regime}  # fmt: skip
    _dispatch(
        "generate",
        holdout_families=list(holdout_family) or None,
        holdout_params=list(holdout_param) or None,
        shard_size=shard_size,
        difficulty={k: v for k, v in dials.items() if v is not None} or None,
        plugin=plugin,
        n=n,
        out=out,
        seed=0 if seed is None else seed,
        beacon=beacon,
        profile=profile,
        split=split,
        twins=twins,
        families=fams,
        workers=workers,
    )


@cli.command()
@click.argument("path", type=click.Path(path_type=Path, exists=True))
@click.option("--out", type=click.Path(path_type=Path), default=None)
def verify(path: Path, out: Path | None) -> None:
    """File-only re-verification of a bundle or dataset directory (no plugin code executed)."""
    _set_network("deny")
    _dispatch("verify", path=path, out=out or (path / "verify_report.json"))


@cli.command()
@click.option("--fault", type=click.Choice(FAULTS), default="all")
@click.option("--n", "n", type=click.IntRange(min=1), default=5, help="Injections per fault.")
@click.option("--seed", type=click.IntRange(min=0), default=0)
@click.option(
    "--out", type=click.Path(path_type=Path), default=Path("artifacts/mutate/report.json")
)
@click.option(
    "--profile",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=Path("configs/default_profile.yaml"),
)
def mutate(fault: str, n: int, seed: int, out: Path, profile: Path) -> None:
    """Run the M1-M16 fault-injection conformance matrix."""
    _set_network("deny")
    _dispatch("mutate", fault=fault, n=n, seed=seed, out=out, profile=profile)


@cli.command()
@click.option(
    "--data", type=click.Path(path_type=Path, exists=True, file_okay=False), required=True
)
@click.option(
    "--out", type=click.Path(path_type=Path), default=Path("artifacts/probes/report.json")
)
@click.option("--seed", type=click.IntRange(min=0), default=0)
@click.option("--folds", type=click.IntRange(min=2), default=5)
def probe(data: Path, out: Path, seed: int, folds: int) -> None:
    """Offline shortcut probes (position, color, GBDT image stats, text-only) + balance + dedup."""
    _set_network("deny")
    _dispatch("probe", data=data, out=out, seed=seed, folds=folds)


@cli.command()
@click.option(
    "--data", type=click.Path(path_type=Path, exists=True, file_okay=False), required=True
)
@click.option(
    "--out", type=click.Path(path_type=Path), default=Path("artifacts/diversity/report.json")
)
@click.option("--n", "n", type=click.IntRange(min=16), default=256)
@click.option("--seed", type=click.IntRange(min=0), default=0)
def diversity(data: Path, out: Path, n: int, seed: int) -> None:
    """Vendi Score of the dataset vs. a recolor-only baseline."""
    _set_network("deny")
    _dispatch("diversity", data=data, out=out, n=n, seed=seed)


@cli.command()
@click.option(
    "--data", type=click.Path(path_type=Path, exists=True, file_okay=False), required=True
)
@click.option(
    "--format", "fmt", type=click.Choice(["harbor", "hf", "rlvr", "manifest", "all"]), default="all"
)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--limit", type=click.IntRange(min=1), default=None)
@click.option(
    "--max-shard-mb",
    type=click.FloatRange(min=0.001),
    default=None,
    help="Close a parquet shard at this size.",
)
def export(data: Path, fmt: str, out: Path, limit: int | None, max_shard_mb: float | None) -> None:
    """Export certified bundles (Harbor, HF parquet, RLVR) and write dataset_manifest.json."""
    _set_network("deny")
    _dispatch("export", data=data, fmt=fmt, out=out, limit=limit, max_shard_mb=max_shard_mb)


@cli.command()
@click.option(
    "--data", type=click.Path(path_type=Path, exists=True, file_okay=False), required=True
)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option(
    "--models",
    type=click.Path(path_type=Path, dir_okay=False),
    default=Path("configs/models.yaml"),
)
@click.option("--offline/--live", "offline", default=True, help="--live spends real money.")
@click.option("--client", type=click.Choice(["replay", "mock"]), default="replay")
@click.option("--replay-dir", type=click.Path(path_type=Path), default=Path("bench_replay"))
@click.option("--budget-usd", type=float, default=None)
@click.option("--track", type=click.Choice(["tangle", "panel", "all"]), default="all")
@click.option("--max-trials", type=click.IntRange(min=10), default=75)
@click.option("--seed", type=click.IntRange(min=0), default=0)
@click.option("--dry-run", is_flag=True, help="Estimate cost only; never touches the network.")
def bench(
    data: Path,
    out: Path,
    models: Path,
    offline: bool,
    client: str,
    replay_dir: Path,
    budget_usd: float | None,
    track: str,
    max_trials: int,
    seed: int,
    dry_run: bool,
) -> None:
    """Adaptive staircase + 3-VLM diagnostic harness (replay/mock offline; --live gated)."""
    live = not offline
    guard_live(live, budget_usd, models, dry_run)
    _dispatch(
        "bench",
        data=data,
        out=out,
        models=models,
        live=live,
        client="openrouter" if live and not dry_run else client,
        replay_dir=replay_dir,
        budget_usd=budget_usd,
        track=track,
        max_trials=max_trials,
        seed=seed,
        dry_run=dry_run,
    )


@cli.command()
@click.option("--golden", type=click.Path(path_type=Path), default=Path("tests/golden/golden.json"))
@click.option("--update-golden", is_flag=True)
@click.option("--seeds-only", is_flag=True, help="Only the seed/content-address known-answer test.")
def selftest(golden: Path, update_golden: bool, seeds_only: bool) -> None:
    """Golden end-to-end self test (or the seed known-answer vector with --seeds-only)."""
    _set_network("deny")
    if seeds_only:
        from knotwork.knotcore.seeds import SELFTEST_EXPECTED, selftest_vector

        got = selftest_vector()
        ok = bool(SELFTEST_EXPECTED) and got == SELFTEST_EXPECTED
        click.echo(json.dumps({"ok": ok, "vector": got}, sort_keys=True))
        sys.exit(EXIT_OK if ok else EXIT_FAIL)
    _dispatch("selftest", golden=golden, update_golden=update_golden)


@cli.command()
@click.option("--artifacts", type=click.Path(path_type=Path), default=Path("artifacts"))
@click.option(
    "--out", type=click.Path(path_type=Path), default=Path("artifacts/report/report.html")
)
def report(artifacts: Path, out: Path) -> None:
    """Build the self-contained report.html from artifacts/."""
    _set_network("deny")
    _dispatch("report", artifacts=artifacts, out=out)


@cli.command(name="telemetry")
@click.option(
    "--compare",
    nargs=2,
    type=click.Path(path_type=Path, exists=True),
    default=None,
    help="Two telemetry.json files (or dataset directories); exit 1 on a regression.",
)
@click.argument("path", type=click.Path(path_type=Path, exists=True), required=False)
def telemetry_cmd(compare: tuple[Path, Path] | None, path: Path | None) -> None:
    """Show one run's factory telemetry, or compare two runs."""
    _set_network("deny")
    from knotwork.pipeline import telemetry

    if compare:
        sys.exit(telemetry.run_compare(*compare))
    if path is None:
        raise click.UsageError("give a telemetry.json / dataset directory, or --compare A B.")
    click.echo(json.dumps(telemetry.load(path), indent=1, sort_keys=True))


@cli.command()
@click.option(
    "--data",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    required=True,
    help="Dataset (or folder of bundles) that holds the failed items.",
)
@click.option(
    "--failures",
    type=click.Path(path_type=Path, exists=True),
    required=True,
    help="failures.jsonl, bench trials.jsonl, or a folder of failure.json files.",
)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option(
    "--profile",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=Path("configs/default_profile.yaml"),
)
@click.option("--limit", type=click.IntRange(min=1), default=None, help="At most this many items.")
def counterfactual(data: Path, failures: Path, out: Path, profile: Path, limit: int | None) -> None:
    """Build certified diagnostic twin suites for failed items."""
    _set_network("deny")
    from knotwork.pipeline.counterfactual import run_counterfactual

    try:
        sys.exit(run_counterfactual(data, failures, out, profile, limit))
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None


@cli.command(name="serve-verifier")
@click.option("--host", default="127.0.0.1", show_default=True, help="Bind address (loopback).")
@click.option("--port", type=click.IntRange(0, 65535), default=8090, show_default=True)
def serve_verifier(host: str, port: int) -> None:
    """Stateless RLVR verifier: GET /health, GET /llms.txt, POST /score, POST /score_batch (offline)."""
    _set_network("deny")
    from knotwork.posttrain.server import run

    sys.exit(run(host, port))


@cli.command(name="bench-throughput")
@click.option("--domain", type=click.Choice(["rack_patch", "tangle", "gauge", "panel", "meterboard",
                                            "pcb"]), default="rack_patch", show_default=True)  # fmt: skip
@click.option("--n", "n", type=click.IntRange(min=1), default=4, show_default=True)
@click.option("--preset", type=click.Choice(["Clean", "Hard logic", "High stress", "CVD"]),
              default="Clean", show_default=True)  # fmt: skip
@click.option("--vcpu-usd-hr", type=click.FloatRange(min=0.0), default=0.04, show_default=True,
              help="Hourly price of one vCPU (spot-cloud baseline).")  # fmt: skip
@click.option("--out", type=click.Path(path_type=Path), default=None,
              help="Keep the generated bundles here (default: a temporary folder).")  # fmt: skip
@click.option("--json", "json_out", type=click.Path(path_type=Path), default=None)
def bench_throughput(
    domain: str, n: int, preset: str, vcpu_usd_hr: float, out: Path | None, json_out: Path | None
) -> None:
    """Measure gen / verify / vCoT ms per item and project USD per 1M certified samples."""
    _set_network("deny")
    from knotwork.posttrain.throughput import run

    sys.exit(run(domain, n, out, json_out, vcpu_usd_hr, preset))


@cli.command(name="posttrain-pack")
@click.option("--results-dir", type=click.Path(path_type=Path, exists=True, file_okay=False),
              required=True, help="A Model Arena session's results folder.")  # fmt: skip
@click.option("--train-budget", type=click.IntRange(min=1), default=None)
@click.option("--approved-only", is_flag=True,
              help="Only items whose latest Human QA review is 'approved'.")  # fmt: skip
def posttrain_pack(results_dir: Path, train_budget: int | None, approved_only: bool) -> None:
    """Export SFT / DPO / GRPO records, curriculum spec, RLVR kit and provenance for a session."""
    _set_network("deny")
    from knotwork.posttrain.curriculum import export_pack

    try:
        done = export_pack(results_dir, train_budget=train_budget, approved_only=approved_only)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None
    click.echo(json.dumps({k: str(v) for k, v in done.items()}, indent=1, sort_keys=True))


@cli.command(name="posttrain-generate")
@click.option("--spec", type=click.Path(path_type=Path, exists=True, dir_okay=False),
              required=True, help="curriculum_spec.json from posttrain-pack.")  # fmt: skip
@click.option("--split", type=click.Choice(["train", "ood"]), default="train", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--workers", type=click.IntRange(min=1), default=1)
@click.option("--limit", type=click.IntRange(min=1), default=None, help="Items per block cap.")
def posttrain_generate(spec: Path, split: str, out: Path, workers: int, limit: int | None) -> None:
    """Render seed-disjoint training (or fresh OOD eval) items from a curriculum spec."""
    _set_network("deny")
    from knotwork.posttrain.curriculum import generate_from_spec

    sys.exit(generate_from_spec(spec, out, split, workers, limit))


@cli.command(name="gate")
@click.option("--suite", type=click.Path(path_type=Path), required=True,
              help="regression_suite.yaml (pinned from Model Arena).")  # fmt: skip
@click.option("--model", "model", required=True, help="Model id to gate, e.g. openai/gpt-5.4.")
@click.option("--mode", type=click.Choice(["mock", "live"]), default="mock", show_default=True,
              help="mock is offline; live calls OpenRouter or --base-url.")  # fmt: skip
@click.option("--provider", type=click.Choice(["openrouter", "openai_compat"]),
              default="openrouter", show_default=True,
              help="Live provider; openai_compat calls --base-url.")  # fmt: skip
@click.option("--base-url", default="",
              help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1 "
              "(key: optional KNOTWORK_CUSTOM_API_KEY).")  # fmt: skip
@click.option("--min-accuracy", type=click.FloatRange(0.0, 1.0), default=None,
              help="Override the suite's min_accuracy.")  # fmt: skip
@click.option("--json-out", type=click.Path(path_type=Path), default=None)
def gate(
    suite: Path, model: str, mode: str, provider: str, base_url: str,
    min_accuracy: float | None, json_out: Path | None,
) -> None:  # fmt: skip
    """CI quality gate over pinned regression cases: exit 0 pass, 1 below threshold, 2 invalid."""
    if mode == "live" and provider == "openai_compat":
        _set_custom_network(base_url)
    elif mode == "live":
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise SafetyRefusal("E_API_KEY_MISSING: --mode live needs OPENROUTER_API_KEY.")
        _set_network("openrouter")
    else:
        _set_network("deny")
    from knotwork.arena.regression import main_gate

    rc, text = main_gate(suite, model, mode, min_accuracy, json_out,  # type: ignore[arg-type]
                         provider=provider, base_url=base_url)  # fmt: skip
    click.echo(text, err=rc == EXIT_USAGE)
    sys.exit(rc)


@cli.command(name="arena-run")
@click.option("--campaign", type=click.Path(path_type=Path, exists=True, dir_okay=False),
              required=True, help="A campaign.yaml exported from Model Arena.")  # fmt: skip
@click.option("--results-dir", type=click.Path(path_type=Path, file_okay=False), default=None,
              help="Override the campaign's results folder.")  # fmt: skip
@click.option("--data-dir", type=click.Path(path_type=Path, file_okay=False), default=None,
              help="Override the campaign's dataset folder.")  # fmt: skip
@click.option("--report", "make_report", is_flag=True,
              help="Also write report.html, report.md and report_metrics.json.")  # fmt: skip
@click.option("--gen-workers", type=click.IntRange(min=1), default=1, show_default=True)
def arena_run(
    campaign: Path, results_dir: Path | None, data_dir: Path | None, make_report: bool,
    gen_workers: int,
) -> None:  # fmt: skip
    """Run (or resume) a declarative Model Arena campaign headlessly."""
    from knotwork.arena.campaign_yaml import load_campaign_yaml, run_campaign

    try:
        cfg = load_campaign_yaml(campaign)
    except ValueError as exc:
        raise click.UsageError(f"invalid campaign: {exc}") from None
    if cfg.mode == "live" and cfg.provider == "openai_compat":
        _set_custom_network(cfg.base_url)
    elif cfg.mode == "live":
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise SafetyRefusal("E_API_KEY_MISSING: a live campaign needs OPENROUTER_API_KEY.")
        _set_network("openrouter")
    else:
        _set_network("deny")
    rc, text = run_campaign(cfg, results_dir, data_dir, make_report, gen_workers)
    click.echo(text)
    sys.exit(rc)


@cli.command(name="plugins")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output.")
def plugins_cmd(as_json: bool) -> None:
    """List built-in and external (entry point) task plugins with source, version and status."""
    _set_network("deny")
    from knotwork.arena.regression import ascii_table
    from knotwork.plugins.registry import list_plugins

    rows = list_plugins()
    if as_json:
        click.echo(json.dumps([r.as_dict() for r in rows], indent=1))
    else:
        click.echo(ascii_table(["name", "source", "version", "status", "origin", "detail"],
                               [[r.name, r.source, r.version, r.status, r.origin, r.detail[:60]]
                                for r in rows]))  # fmt: skip
    sys.exit(
        EXIT_OK if all(r.status == "ok" for r in rows if r.source != "external") else EXIT_FAIL
    )


@cli.command(name="new-plugin")
@click.argument("name")
@click.option("--dest", type=click.Path(path_type=Path), default=Path("src/knotwork/plugins"))
def new_plugin(name: str, dest: Path) -> None:
    """Scaffold a new TaskPlugin package (adds zero lines to knotcore)."""
    if not re.fullmatch(r"[a-z][a-z0-9_]{2,30}", name) or name in PLUGINS:
        raise click.UsageError("NAME must match [a-z][a-z0-9_]{2,30} and not be a core plugin.")
    _dispatch("new-plugin", name=name, dest=dest)


def main() -> None:
    cli(prog_name="knot")


if __name__ == "__main__":
    main()
