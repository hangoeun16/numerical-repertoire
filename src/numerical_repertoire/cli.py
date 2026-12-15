"""Local command-line interface; no network calls or raw conversation output."""

import argparse
import json
import sys
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

from . import __version__, describe, lag
from .ablation import suffix_ablation, topk_ablation
from .config import DescribeConfig, LagConfig, PermutationConfig, SelectionConfig
from .extract import extract_engagement
from .io.chatgpt import ArchiveAudit, iter_conversations, messages
from .io.counters import read_counters, write_counters
from .permutation import permutation_test
from .selection import populations


def _list(value):
    parts = tuple(s.strip() for s in value.split(","))
    if not all(parts):
        raise argparse.ArgumentTypeError("Expected comma-separated nonempty values")
    return parts


def _ints(value):
    try:
        return tuple(int(v) for v in _list(value))
    except ValueError as e:
        raise argparse.ArgumentTypeError("Expected comma-separated integers") from e


def _floats(value):
    try:
        return tuple(float(v) for v in _list(value))
    except ValueError as e:
        raise argparse.ArgumentTypeError("Expected comma-separated numbers") from e


def _destination(args, *, required=False):
    if not args.output:
        if required:
            raise ValueError("Output path is required")
        return None
    output = Path(args.output).expanduser()
    source = Path(args.input).expanduser()
    if output.resolve() == source.resolve() or (
        output.exists() and source.is_file() and output.samefile(source)
    ):
        raise ValueError("Output must not overwrite input")
    if source.is_dir() and output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Write output outside the source archive directory")
    if output.exists() and not args.force:
        raise ValueError("Output already exists; use --force to overwrite")
    return output


def _open_output(path, force):
    return path.open("w" if force else "x", encoding="utf-8", newline="")


def _extract(args):
    target = _destination(args, required=True)
    audit = ArchiveAudit()
    skipped = matched = 0
    counters = []
    # IDs follow the input's valid-record order, even when a title filter is used.
    # Do not write source paths, selectors, conversation IDs, titles or raw text.
    for number, conv in enumerate(iter_conversations(args.input, audit), 1):
        if args.title and conv.raw.get("title") not in args.title:
            continue
        if args.conversation_id and conv.key not in {"id:" + x for x in args.conversation_id}:
            continue
        matched += 1
        try:
            msgs = messages(conv, policy=args.policy)
        except (ValueError, KeyError, TypeError, AttributeError):
            if args.strict:
                raise ValueError("Invalid active path or message record in selected conversation")
            skipped += 1
            continue
        extracted = extract_engagement(msgs, author=args.author, broad=args.broad, rules=args.rules)
        counters.extend(replace(r, conversation_key=f"C{number:04d}") for r in extracted)
    if not counters:
        raise ValueError("No matching counter candidates; no output was written")
    with _open_output(target, args.force) as stream:
        write_counters(stream, counters)
    print(
        json.dumps(
            dict(
                archive=asdict(audit),
                selected_conversations=matched,
                invalid_selected_paths=skipped,
                counter_candidates=len(counters),
                policy=args.policy,
                author=args.author,
                broad=args.broad,
                rules=args.rules,
            ),
            ensure_ascii=False,
        ),
        file=sys.stderr,
    )


def _selection(args):
    cfg = SelectionConfig(
        conversations=args.conversations,
        kinds=args.kinds,
        formats=args.formats,
        models=args.models,
        platforms=args.platforms,
        author=args.author,
        group_by=args.group_by,
        pool=args.pool,
        min_value=args.min_value,
        max_value=args.max_value,
    )
    data = read_counters(args.input)
    if args.preserve_model_positions:
        if not cfg.models or "model" not in cfg.pool:
            raise ValueError("--preserve-model-positions requires --models and --pool model")
        groups = []
        for p in populations(data, replace(cfg, models=())):
            filtered = tuple(r for r in p.observations if r.model in cfg.models)
            if filtered:
                warnings = tuple(w for w in p.warnings if not w.startswith("Mixed model:"))
                if len({r.model for r in filtered}) > 1:
                    warnings += ("Mixed model: " + ", ".join(sorted({r.model for r in filtered})),)
                warnings += ("Model filter applied after assigning counter positions",)
                groups.append(replace(p, observations=filtered, warnings=warnings, config=cfg))
    else:
        groups = populations(data, cfg)
    if not groups:
        raise ValueError("No observations matched the selection")
    return cfg, groups


def _lag_config(args):
    return LagConfig(
        distance=args.distance,
        scope=args.scope,
        metric=args.metric,
        near_max=args.near,
        far_min=args.far,
        min_pairs=args.min_pairs,
        magnitude_scheme=args.magnitude_scheme,
        magnitude_edges=args.magnitude_edges,
        suffix_width=args.suffix_width,
    )


def _perm_config(args):
    return PermutationConfig(
        iterations=args.iterations,
        seed=args.seed,
        blocks=args.blocks,
        include_null=args.include_null,
    )


def _describe(rows, args, config):
    if args.mode == "summary":
        return dict(
            summary=describe.summary(rows, config),
            suffix_counts=describe.suffix_counts(rows, width=args.suffix_width),
            ending_counts=describe.ending_counts(rows),
        )
    if args.mode == "windows":
        return describe.matched_windows(rows, config)
    if args.mode == "rarefaction":
        result = describe.rarefaction(rows, config)
        if not args.include_samples:
            result.pop("samples")
        return result
    if args.mode == "rolling":
        return describe.rolling(rows, config)
    if args.suffix is None or args.total_replies is None:
        raise ValueError("suffix-progression requires --suffix and --total-replies")
    return describe.suffix_progression(
        rows, suffix=args.suffix, total_replies=args.total_replies, portions=args.portions
    )


def _analysis(args):
    target = _destination(args)
    selection, groups = _selection(args)
    settings = dict(
        selection=selection.to_dict(), preserve_model_positions=args.preserve_model_positions
    )
    if args.command == "summary":
        dc = DescribeConfig(
            seed=args.seed,
            sample_size=args.sample_size,
            resamples=args.resamples,
            window=args.window,
            stride=args.stride,
            exclude_leading_digit=args.exclude_leading_digit,
        )
        settings.update(
            describe=dc.to_dict(),
            mode=args.mode,
            suffix=args.suffix,
            suffix_width=args.suffix_width,
            total_replies=args.total_replies,
            portions=args.portions,
            include_samples=args.include_samples,
        )

        def run(rows):
            return _describe(rows, args, dc)
    else:
        lc = _lag_config(args)
        settings["lag"] = lc.to_dict()
        if args.command == "lag":
            settings["mode"] = args.mode
            fn = {
                "near-far": lag.near_far,
                "profile": lag.lag_profile,
                "within-near": lag.within_near,
                "sensitivity": lag.sensitivity,
            }[args.mode]

            def run(rows):
                return fn(rows, lc)
        else:
            pc = _perm_config(args)
            settings["permutation"] = pc.to_dict()
            if args.command == "permute":

                def run(rows):
                    return permutation_test(rows, lc, pc)
            else:
                settings.update(
                    mode=args.mode, weight_mode=args.weight_mode, ks=args.ks, suffix=args.suffix
                )
                if args.mode == "suffix":
                    if args.suffix is None:
                        raise ValueError("Suffix ablation requires --suffix")

                    def run(rows):
                        return suffix_ablation(
                            rows,
                            args.suffix,
                            lag_config=lc,
                            config=pc,
                            weight_mode=args.weight_mode,
                        )
                else:

                    def run(rows):
                        return topk_ablation(
                            rows, args.ks, lag_config=lc, config=pc, weight_mode=args.weight_mode
                        )

    reports = []
    for p in groups:
        warnings = list(p.warnings)
        if args.command != "summary":
            replies = [r.reply_index for r in p.observations]
            if args.command in ("permute", "ablate") and any(args.blocks) and None in replies:
                raise ValueError(
                    "Temporal blocks require reply indices. Use --blocks 0 "
                    "with --distance counter --scope all_pairs for user counters."
                )
            uses_near_far = args.command != "lag" or args.mode == "near-far"
            if uses_near_far and args.distance == "reply" and None not in replies:
                if max(replies) - min(replies) < args.far:
                    warnings.append(
                        "Far threshold exceeds the observed reply span; "
                        "choose a smaller --far (and --near) or use --mode profile with lag."
                    )
        reports.append(
            dict(
                population=dict(p.key),
                warnings=warnings,
                n=len(p.observations),
                result=run(p.observations),
            )
        )
    report = dict(
        package_version=__version__, command=args.command, settings=settings, populations=reports
    )
    # JSON serialization before opening prevents partially written output on invalid results.
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if target is None:
        sys.stdout.write(payload)
    else:
        with _open_output(target, args.force) as stream:
            stream.write(payload)


def _io(parser, *, required=False):
    parser.add_argument("input", help="Local input file or archive")
    parser.add_argument(
        "-o", "--output", required=required, help="Output path (JSON for analysis; default stdout)"
    )
    parser.add_argument(
        "--force", action="store_true", help="Allow replacing an existing output (never input)"
    )


def _select_args(parser):
    for name, alias in (
        ("conversations", "conversation"),
        ("kinds", "kind"),
        ("formats", "format"),
        ("models", "model"),
        ("platforms", "platform"),
    ):
        parser.add_argument(
            "--" + name, "--" + alias, type=_list, default=(), help="Comma-separated filters"
        )
    parser.add_argument("--author", choices=("assistant", "user"), default="assistant")
    parser.add_argument("--group-by", type=_list, default=("kind", "format", "model"))
    parser.add_argument(
        "--pool", type=_list, default=(), help="Comma-separated axes to pool explicitly"
    )
    parser.add_argument("--min-value", type=float, default=0)
    parser.add_argument("--max-value", type=float)
    parser.add_argument(
        "--preserve-model-positions",
        action="store_true",
        help="Filter models after positioning; requires --models and --pool model",
    )


def _lag_args(parser):
    parser.add_argument("--distance", choices=("counter", "reply"), default="counter")
    parser.add_argument(
        "--scope", choices=("all_pairs", "cross_response", "same_response"), default="all_pairs"
    )
    parser.add_argument(
        "--metric", choices=("exact", "integer_suffix", "decimal_digit"), default="exact"
    )
    parser.add_argument(
        "--near",
        type=int,
        default=20,
        help="Near threshold in selected distance units (default: 20)",
    )
    parser.add_argument(
        "--far",
        type=int,
        default=300,
        help="Far threshold in selected distance units (default: 300)",
    )
    parser.add_argument("--min-pairs", type=int, default=100)
    parser.add_argument("--magnitude-scheme", choices=(*lag.SCHEMES, "custom"), default="original")
    parser.add_argument("--magnitude-edges", type=_floats, default=())
    parser.add_argument("--suffix-width", type=int, default=3)


def _perm_args(parser):
    parser.add_argument("--iterations", type=int, default=999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--blocks",
        type=_ints,
        default=(0, 25, 50, 100, 200),
        help="Reply block sizes; use 0 for magnitude-only shuffling (required for user counters)",
    )
    parser.add_argument("--include-null", action="store_true")


def parser():
    p = argparse.ArgumentParser(prog="numerical-repertoire", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    subs = p.add_subparsers(dest="command", required=True)
    e = subs.add_parser("extract", help="Extract counter candidates from a local ChatGPT export")
    _io(e, required=True)
    e.add_argument(
        "--title", action="append", help="Exact conversation title; repeat to select several"
    )
    e.add_argument(
        "--conversation-id", action="append", help="Exact source conversation ID (local filter)"
    )
    e.add_argument("--policy", choices=("graph", "legacy"), default="graph")
    e.add_argument(
        "--rules",
        choices=("v2", "v3"),
        default="v2",
        help="Extraction rule version (v2 reproduces the published study; v3 allows terminal punctuation)",
    )
    e.add_argument("--author", choices=("assistant", "user"), default="assistant")
    e.add_argument("--broad", action="store_true")
    e.add_argument(
        "--strict", action="store_true", help="Fail on invalid selected paths instead of skipping"
    )
    for command, helptext in (
        ("summary", "Descriptive measures"),
        ("lag", "Distance-conditioned collisions"),
        ("permute", "Conditional permutation tests"),
        ("ablate", "Top-k or suffix-family removal"),
    ):
        a = subs.add_parser(command, help=helptext)
        _io(a)
        _select_args(a)
        if command == "summary":
            a.add_argument(
                "--mode",
                choices=("summary", "windows", "rolling", "rarefaction", "suffix-progression"),
                default="summary",
            )
            a.add_argument("--seed", type=int, default=42)
            a.add_argument("--sample-size", type=int, default=79)
            a.add_argument("--resamples", type=int, default=1000)
            a.add_argument(
                "--include-samples",
                action="store_true",
                help="Include individual rarefaction draws in JSON",
            )
            a.add_argument("--window", type=int, default=79)
            a.add_argument("--stride", type=int, default=10)
            a.add_argument("--exclude-leading-digit", action="store_true")
            a.add_argument("--suffix-width", type=int, default=3)
            a.add_argument("--suffix")
            a.add_argument("--total-replies", type=int)
            a.add_argument("--portions", type=int, default=5)
        else:
            _lag_args(a)
            if command == "lag":
                a.add_argument(
                    "--mode",
                    choices=("near-far", "profile", "within-near", "sensitivity"),
                    default="near-far",
                )
            else:
                _perm_args(a)
                if command == "ablate":
                    a.add_argument("--mode", choices=("topk", "suffix"), required=True)
                    a.add_argument("--ks", type=_ints, default=(0, 1, 3, 5, 10, 20))
                    a.add_argument("--suffix")
                    a.add_argument(
                        "--weight-mode",
                        choices=("adaptive", "fixed_support_weights"),
                        default="fixed_support_weights",
                    )
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.command == "extract":
            _extract(args)
        else:
            _analysis(args)
    except (ValueError, OSError, TypeError, zipfile.BadZipFile) as e:
        p.exit(2, f"error: {e}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
