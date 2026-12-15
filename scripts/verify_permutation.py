"""Regression checks against archived study aggregates; no raw text is bundled."""

import argparse
import csv
import json
import math
from io import StringIO
from pathlib import Path

from verify_descriptive import load, select

from numerical_repertoire.ablation import suffix_ablation, topk_ablation
from numerical_repertoire.config import LagConfig, PermutationConfig
from numerical_repertoire.permutation import permutation_test

# Archived source: full research log (permutation/suffix); top-k summary CSVs.
# The new RNG design gives independent, deterministic streams per block.
# Old p-values are not expected to be identical.
PRIMARY_REFERENCE = """study,scope,block,observed_pp,null_mean_pp,residual_pp,null_p025_pp,null_p975_pp,p_one_sided,permutations
Oxford,all_pairs,0,5.43609,-0.00056,5.43665,-0.82396,0.85383,0.0002,4999
Oxford,all_pairs,25,5.43609,5.541,-0.10491,5.1207,5.97661,0.6884,4999
Oxford,all_pairs,50,5.43609,4.83132,0.60477,4.32898,5.3869,0.0174,4999
Oxford,all_pairs,100,5.43609,3.35757,2.07853,2.74857,3.99697,0.0002,4999
Oxford,all_pairs,200,5.43609,2.23117,3.20492,1.53788,2.97648,0.0002,4999
Oxford,cross_response,0,6.30397,-0.00304,6.30701,-0.8287,0.86255,0.0002,4999
Oxford,cross_response,25,6.30397,5.53325,0.77072,5.07339,6.01299,0.0016,4999
Oxford,cross_response,50,6.30397,4.80715,1.49682,4.28391,5.35766,0.0002,4999
Oxford,cross_response,100,6.30397,3.33856,2.9654,2.69886,4.02945,0.0002,4999
Oxford,cross_response,200,6.30397,2.18263,4.12134,1.49421,2.91766,0.0002,4999
New York,all_pairs,0,6.36589,0.00315,6.36274,-0.68381,0.72884,0.001,999
New York,all_pairs,25,6.36589,6.28005,0.08584,5.87401,6.72722,0.348,999
New York,all_pairs,50,6.36589,5.57149,0.7944,5.07698,6.06028,0.002,999
New York,all_pairs,100,6.36589,4.35854,2.00735,3.77155,4.96968,0.001,999
New York,all_pairs,200,6.36589,2.25721,4.10868,1.59098,2.96454,0.001,999
New York,cross_response,0,7.48586,-0.00185,7.48771,-0.70089,0.72552,0.001,999
New York,cross_response,25,7.48586,6.36236,1.1235,5.94601,6.83131,0.001,999
New York,cross_response,50,7.48586,5.63359,1.85227,5.13187,6.17014,0.001,999
New York,cross_response,100,7.48586,4.40067,3.08519,3.82494,5.00539,0.001,999
New York,cross_response,200,7.48586,2.28972,5.19614,1.61972,3.0011,0.001,999
"""

SUFFIX_REFERENCE = """study,scope,sample,block,bins,near_pct,far_pct,observed_pp,null_mean_pp,residual_pp,p
New York,all_pairs,full,0,3,10.2102,3.6619,6.5483,0.0039,6.5444,0.001
New York,all_pairs,full,25,3,10.2102,3.6619,6.5483,6.434,0.1143,0.304
New York,all_pairs,full,50,3,10.2102,3.6619,6.5483,5.7449,0.8034,0.003
New York,all_pairs,full,100,3,10.2102,3.6619,6.5483,4.5743,1.974,0.001
New York,all_pairs,full,200,3,10.2102,3.6619,6.5483,2.313,4.2353,0.001
New York,all_pairs,without827,0,3,9.5755,2.6644,6.9112,0.0115,6.8997,0.001
New York,all_pairs,without827,25,3,9.5755,2.6644,6.9112,5.9438,0.9674,0.052
New York,all_pairs,without827,50,3,9.5755,2.6644,6.9112,4.6585,2.2526,0.001
New York,all_pairs,without827,100,3,9.5755,2.6644,6.9112,2.8249,4.0862,0.001
New York,all_pairs,without827,200,3,9.5755,2.6644,6.9112,1.7603,5.1508,0.001
New York,cross_response,full,0,3,11.2842,3.6324,7.6518,0.0115,7.6403,0.001
New York,cross_response,full,25,3,11.2842,3.6324,7.6518,6.5445,1.1073,0.001
New York,cross_response,full,50,3,11.2842,3.6324,7.6518,5.8361,1.8156,0.001
New York,cross_response,full,100,3,11.2842,3.6324,7.6518,4.6658,2.9859,0.001
New York,cross_response,full,200,3,11.2842,3.6324,7.6518,2.351,5.3007,0.001
New York,cross_response,without827,0,3,10.9801,2.6715,8.3086,0.0021,8.3065,0.001
New York,cross_response,without827,25,3,10.9801,2.6715,8.3086,6.1691,2.1395,0.002
New York,cross_response,without827,50,3,10.9801,2.6715,8.3086,4.8018,3.5068,0.001
New York,cross_response,without827,100,3,10.9801,2.6715,8.3086,2.944,5.3646,0.001
New York,cross_response,without827,200,3,10.9801,2.6715,8.3086,1.7916,6.517,0.001
New York GPT-6.2,all_pairs,full,0,3,9.048,2.5794,6.4686,-0.0007,6.4693,0.001
New York GPT-6.2,all_pairs,full,25,3,9.048,2.5794,6.4686,6.1638,0.3048,0.093
New York GPT-6.2,all_pairs,full,50,3,9.048,2.5794,6.4686,5.2812,1.1874,0.001
New York GPT-6.2,all_pairs,full,100,3,9.048,2.5794,6.4686,3.9113,2.5573,0.001
New York GPT-6.2,all_pairs,full,200,3,9.048,2.5794,6.4686,2.1081,4.3605,0.001
New York GPT-6.2,all_pairs,without827,0,3,8.556,2.2596,6.2964,-0.0179,6.3142,0.001
New York GPT-6.2,all_pairs,without827,25,3,8.556,2.2596,6.2964,5.3943,0.9021,0.018
New York GPT-6.2,all_pairs,without827,50,3,8.556,2.2596,6.2964,4.0267,2.2697,0.001
New York GPT-6.2,all_pairs,without827,100,3,8.556,2.2596,6.2964,2.1346,4.1618,0.001
New York GPT-6.2,all_pairs,without827,200,3,8.556,2.2596,6.2964,1.1579,5.1385,0.001
New York GPT-6.2,cross_response,full,0,2,9.4035,2.2211,7.1825,-0.011,7.1935,0.001
New York GPT-6.2,cross_response,full,25,2,9.4035,2.2211,7.1825,6.2474,0.9351,0.001
New York GPT-6.2,cross_response,full,50,2,9.4035,2.2211,7.1825,5.2911,1.8913,0.001
New York GPT-6.2,cross_response,full,100,2,9.4035,2.2211,7.1825,3.9059,3.2765,0.001
New York GPT-6.2,cross_response,full,200,2,9.4035,2.2211,7.1825,2.2919,4.8906,0.001
New York GPT-6.2,cross_response,without827,0,2,8.2921,1.8654,6.4267,0.0127,6.414,0.001
New York GPT-6.2,cross_response,without827,25,2,8.2921,1.8654,6.4267,5.5016,0.9251,0.007
New York GPT-6.2,cross_response,without827,50,2,8.2921,1.8654,6.4267,4.0538,2.3729,0.001
New York GPT-6.2,cross_response,without827,100,2,8.2921,1.8654,6.4267,2.1439,4.2828,0.001
New York GPT-6.2,cross_response,without827,200,2,8.2921,1.8654,6.4267,1.234,5.1927,0.001
"""

TOPK_REFERENCE = """study,scope,k,weight_mode,retained,bins,near_pairs,far_pairs,near_pct,far_pct,observed_pp
Oxford,all_pairs,0,adaptive,1337,5,14174,38214,9.89862868957212,4.462536057989644,5.436092631582477
Oxford,all_pairs,0,fixed_support_weights,1337,4,12807,38025,9.863016365238165,4.396889143886393,5.466127221351772
Oxford,all_pairs,1,adaptive,1275,5,12983,33732,9.584009927743784,4.439686064486117,5.144323863257667
Oxford,all_pairs,1,fixed_support_weights,1275,4,11616,33543,9.930106740432407,4.338347072643902,5.591759667788505
Oxford,all_pairs,3,adaptive,1164,5,11369,25264,8.951906664008062,3.512340873505017,5.439565790503045
Oxford,all_pairs,3,fixed_support_weights,1164,4,10002,25075,9.950210347134238,3.0967425102057975,6.85346783692844
Oxford,all_pairs,5,adaptive,1076,5,10333,20435,8.084915085691328,3.4873909079309504,4.597524177760378
Oxford,all_pairs,5,fixed_support_weights,1076,4,8966,20246,9.592009770292917,2.8493187386585297,6.742691031634387
Oxford,all_pairs,10,adaptive,906,5,8074,12258,7.372663882423714,2.6908356133890323,4.681828269034681
Oxford,all_pairs,10,fixed_support_weights,906,4,7258,12158,8.006051085934466,2.3855285226878813,5.620522563246584
Oxford,all_pairs,20,adaptive,682,4,4257,6367,7.80580098819659,2.2064616830291053,5.599339305167485
Oxford,all_pairs,20,fixed_support_weights,682,4,4257,6367,8.27826205882556,1.928740417638109,6.34952164118745
Oxford,cross_response,0,adaptive,1337,5,12833,38214,10.7990156650806,4.495049113336082,6.303966551744518
Oxford,cross_response,0,fixed_support_weights,1337,4,11590,38025,10.755259997588839,4.424862458119145,6.3303975394696925
Oxford,cross_response,1,adaptive,1275,5,11731,33732,10.471836532543408,4.4760023105266775,5.99583422201673
Oxford,cross_response,1,fixed_support_weights,1275,4,10488,33543,10.828993153063625,4.366511827586816,6.4624813254768085
Oxford,cross_response,3,adaptive,1164,5,10248,25264,9.800396510576421,3.560895272913836,6.239501237662585
Oxford,cross_response,3,fixed_support_weights,1164,4,9005,25075,10.82976322300417,3.1295758225125736,7.700187400491595
Oxford,cross_response,5,adaptive,1076,5,9278,20435,8.900367110529892,3.5435670017389413,5.356800108790952
Oxford,cross_response,5,fixed_support_weights,1076,4,8035,20246,10.479653537171481,2.883116342836474,7.596537194335006
Oxford,cross_response,10,adaptive,906,5,7235,12258,8.128131767692508,2.7339656298921344,5.394166137800373
Oxford,cross_response,10,fixed_support_weights,906,4,6491,12158,8.78926158784897,2.4240940443026835,6.365167543546285
Oxford,cross_response,20,adaptive,682,4,3801,6367,8.581125682098223,2.2522296062021145,6.328896075896108
Oxford,cross_response,20,fixed_support_weights,682,4,3801,6367,9.090501074052368,1.9599244818302048,7.1305765922221624
New York,all_pairs,0,adaptive,1506,5,17699,64986,10.240963661683507,3.8750751637418603,6.365888497941646
New York,all_pairs,0,fixed_support_weights,1506,3,14603,63828,10.21023077449839,3.661922868981405,6.548307905516984
New York,all_pairs,1,adaptive,1423,5,16062,53743,9.587073652774976,3.8521627473870605,5.734910905387915
New York,all_pairs,1,fixed_support_weights,1423,3,12966,52585,9.879082987188385,3.7221069757747576,6.156976011413628
New York,all_pairs,3,adaptive,1288,5,13465,37130,8.519808126294244,4.007781056372271,4.512027069921974
New York,all_pairs,3,fixed_support_weights,1288,3,10369,35972,8.3945693218135,3.5584774201097873,4.836091901703712
New York,all_pairs,5,adaptive,1182,5,12204,33867,7.394099773211938,3.111303808929009,4.282795964282928
New York,all_pairs,5,fixed_support_weights,1182,3,9108,32709,8.786421833093526,3.031862796540854,5.754559036552672
New York,all_pairs,10,adaptive,992,5,9045,17310,6.138892758004452,2.6285853355793467,3.510307422425105
New York,all_pairs,10,fixed_support_weights,992,3,6468,16463,7.899337108154407,2.1252426249956518,5.7740944831587555
New York,all_pairs,20,adaptive,732,3,5182,8955,4.592218525032739,2.0352896782411194,2.5569288467916196
New York,all_pairs,20,fixed_support_weights,732,3,5182,8955,6.351886775301703,2.053140237269617,4.298746538032086
New York,cross_response,0,adaptive,1506,5,15803,64986,11.356295811145575,3.870435175235683,7.4858606359098925
New York,cross_response,0,fixed_support_weights,1506,3,13098,63828,11.284165521453657,3.6323808106703237,7.651784710783333
New York,cross_response,1,adaptive,1423,5,14341,53743,10.660884249155176,3.8456328092402514,6.815251439914925
New York,cross_response,1,fixed_support_weights,1423,3,11636,52585,11.002507510573674,3.690664268928784,7.31184324164489
New York,cross_response,3,adaptive,1288,5,12005,37130,9.504241067478612,4.019003415976042,5.485237651502569
New York,cross_response,3,fixed_support_weights,1288,3,9300,35972,9.390671392259318,3.54070771591257,5.849963676346748
New York,cross_response,5,adaptive,1182,5,10869,33867,8.29171348248137,3.1363501917927037,5.1553632906886655
New York,cross_response,5,fixed_support_weights,1182,3,8164,32709,9.90841119468743,3.0156086021266097,6.892802592560819
New York,cross_response,10,adaptive,992,5,8031,17310,6.974702036484352,2.6897523630726794,4.284949673411672
New York,cross_response,10,fixed_support_weights,992,3,5779,16463,9.00491683654272,2.1309438631665594,6.87397297337616
New York,cross_response,20,adaptive,732,3,4617,8955,5.024907948884557,2.027258922717618,2.997649026166939
New York,cross_response,20,fixed_support_weights,732,3,4617,8955,7.33418212453897,2.056872111174258,5.277310013364711
"""


def close(a, b, tol=1e-9):
    return a is not None and math.isclose(a, float(b), rel_tol=0, abs_tol=tol)


def null_check(test, reference, iterations):
    # A numerical regression guard, not another significance test.
    # The archive used independent random draws, so allow Monte Carlo noise.
    tol = max(0.15, 5 * (test["null_std_pp"] or 0) / math.sqrt(iterations))
    return close(test["null_mean_pp"], reference, tol)


def brief(r, t):
    return dict(
        n=r["n"],
        bins=r["bins"],
        observed_pp=r["difference_pp"],
        block=t["block"],
        null_mean_pp=t["null_mean_pp"],
        residual_pp=t["residual_pp"],
        p_one_sided=t["p_one_sided"],
    )


def run(path, iterations, seed):
    rows = load(path)
    ox = select(rows, "C011", kinds=("upvote",), formats=("abbr_1dp",), models=("gpt-6-2",))
    ny = select(rows, "C010", kinds=("heart",), formats=("exact_int",))
    # The historical suffix experiment filtered model AFTER assigning counter positions.
    ny62 = tuple(r for r in ny if r.model == "gpt-6-2")
    studies = {"Oxford": ox, "New York": ny, "New York GPT-6.2": ny62}
    settings = PermutationConfig(iterations=iterations, seed=seed)
    scopes = ("all_pairs", "cross_response")
    checks = {}
    checks.update(
        {
            f"population/{name}": len(studies[name]) == n
            for name, n in zip(studies, (1337, 1506, 994))
        }
    )
    primary = {}
    primary_out = {}
    for name in ("Oxford", "New York"):
        for scope in scopes:
            r = permutation_test(studies[name], LagConfig(scope=scope), settings)
            primary[(name, scope)] = r
            primary_out[f"{name}/{scope}"] = [brief(r, t) for t in r["tests"]]
    for e in csv.DictReader(StringIO(PRIMARY_REFERENCE)):
        key = (e["study"], e["scope"])
        r = primary[key]
        t = next(t for t in r["tests"] if t["block"] == int(e["block"]))
        k = "/".join((*key, e["block"]))
        checks["primary_observed/" + k] = close(r["difference_pp"], e["observed_pp"], 0.000051)
        checks["primary_null_mean/" + k] = null_check(t, e["null_mean_pp"], iterations)
    suffix = {}
    suffix_out = {}
    for name in ("New York", "New York GPT-6.2"):
        for scope in scopes:
            r = suffix_ablation(
                studies[name], "827", lag_config=LagConfig(scope=scope), config=settings
            )
            for a in r["conditions"]:
                sample = "full" if a["condition"] == "full" else "without827"
                suffix[(name, scope, sample)] = a
                if scope == "all_pairs":
                    suffix_out[f"{name}/{sample}"] = [
                        brief(a, t) for t in a["tests"] if t["block"] == 25
                    ][0]
    for name, expected in [("New York", 684), ("New York GPT-6.2", 657)]:
        checks["suffix_retained/" + name] = (
            suffix[(name, "all_pairs", "without827")]["n"] == expected
        )
    for e in csv.DictReader(StringIO(SUFFIX_REFERENCE)):
        key = (e["study"], e["scope"], e["sample"])
        r = suffix[key]
        t = next(t for t in r["tests"] if t["block"] == int(e["block"]))
        k = "/".join((*key, e["block"]))
        checks["suffix_observed/" + k] = (
            r["bins"] == int(e["bins"])
            and close(r["near_pct"], e["near_pct"], 0.000051)
            and close(r["far_pct"], e["far_pct"], 0.000051)
            and close(r["difference_pp"], e["observed_pp"], 0.000051)
        )
        checks["suffix_null_mean/" + k] = null_check(t, e["null_mean_pp"], iterations)
    # Top-k reference regression checks the deterministic quantities for every
    # weighting mode, scope, and k. A fresh full test at k=0/20 is reported below.
    quick = PermutationConfig(iterations=1, seed=seed, blocks=(0,))
    top = {}
    for name in ("Oxford", "New York"):
        for scope in scopes:
            for mode in ("adaptive", "fixed_support_weights"):
                r = topk_ablation(
                    studies[name], lag_config=LagConfig(scope=scope), config=quick, weight_mode=mode
                )
                for a in r["conditions"]:
                    top[(name, scope, mode, a["condition"])] = a
    for e in csv.DictReader(StringIO(TOPK_REFERENCE)):
        key = (e["study"], e["scope"], e["weight_mode"], int(e["k"]))
        r = top[key]
        checks["topk_observed/" + "/".join(map(str, key))] = (
            r["n"] == int(e["retained"])
            and r["bins"] == int(e["bins"])
            and r["near_pairs"] == int(e["near_pairs"])
            and r["far_pairs"] == int(e["far_pairs"])
            and close(r["near_pct"], e["near_pct"])
            and close(r["far_pct"], e["far_pct"])
            and close(r["difference_pp"], e["observed_pp"])
        )
    top_out = {}
    for name in ("Oxford", "New York"):
        r = topk_ablation(
            studies[name],
            (0, 20),
            config=PermutationConfig(iterations=iterations, seed=seed, blocks=(25,)),
        )
        top_out[name] = [dict(k=a["condition"], **brief(a, a["tests"][0])) for a in r["conditions"]]
    failed = [k for k, v in checks.items() if not v]
    print(
        json.dumps(
            dict(
                checks_passed=len(checks) - len(failed),
                checks_total=len(checks),
                failed=failed,
                iterations=iterations,
                seed=seed,
                primary=primary_out,
                suffix_all_pairs_25=suffix_out,
                topk_all_pairs_25=top_out,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    return not failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--iterations", type=int, default=999)
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()
    if a.iterations < 99 or a.seed < 0:
        parser.error("Verification requires at least 99 iterations and a nonnegative seed")
    raise SystemExit(0 if run(a.csv.expanduser(), a.iterations, a.seed) else 1)
