"""Validate Phase 4 against the published study populations and archived aggregates."""

import argparse
import csv
import json
import math
from dataclasses import replace
from io import StringIO
from pathlib import Path

from verify_descriptive import load, select

from numerical_repertoire.config import LagConfig
from numerical_repertoire.lag import lag_profile, near_far, sensitivity, within_near

# Frozen aggregate reference values, not input data. Sensitivity rows were
# archived to four decimal places; reply-distance rows retain full precision.
SENSITIVITY_REFERENCE = """study,scheme,near_max,far_min,bins,near_pairs,far_pairs,near_pct,far_pct,difference_pp,ratio
Oxford,original,20,300,5,14174,38214,9.8986,4.4625,5.4361,2.2182
Oxford,original,10,200,5,7209,71334,9.3494,5.9012,3.4483,1.5843
Oxford,original,50,300,5,34416,38214,10.5535,4.337,6.2165,2.4333
Oxford,original,20,200,5,14174,71334,9.715,5.9011,3.8139,1.6463
Oxford,original,20,400,4,12807,18259,10.4824,3.5896,6.8929,2.9202
Oxford,narrow_5k,20,300,7,9441,17980,13.2457,8.4029,4.8428,1.5763
Oxford,narrow_5k,10,200,6,4706,36485,11.411,8.427,2.984,1.3541
Oxford,narrow_5k,50,300,7,22795,17980,14.024,8.2534,5.7706,1.6992
Oxford,narrow_5k,20,200,8,9559,37379,12.6792,9.3986,3.2806,1.3491
Oxford,narrow_5k,20,400,6,9277,7559,13.1902,7.217,5.9732,1.8277
Oxford,wide_10k,20,300,4,14000,58545,8.6571,3.1866,5.4705,2.7167
Oxford,wide_10k,10,200,5,7237,101273,8.9125,4.5446,4.3679,1.9611
Oxford,wide_10k,50,300,4,34213,58545,8.5261,3.0753,5.4508,2.7724
Oxford,wide_10k,20,200,5,14317,101273,9.1709,4.5781,4.5928,2.0032
Oxford,wide_10k,20,400,4,14000,28739,8.3033,2.4585,5.8448,3.3774
Oxford,log_1.5,20,300,7,8740,14372,14.7956,11.6093,3.1864,1.2745
Oxford,log_1.5,10,200,8,4651,32128,13.721,12.7545,0.9665,1.0758
Oxford,log_1.5,50,300,7,21299,14372,16.349,11.8181,4.5309,1.3834
Oxford,log_1.5,20,200,8,9093,32128,14.5362,12.6233,1.9129,1.1515
Oxford,log_1.5,20,400,6,7620,5944,16.4904,11.3558,5.1346,1.4522
Oxford,quantile_10,20,300,10,8754,11435,18.818,14.4709,4.3471,1.3004
Oxford,quantile_10,10,200,10,4496,25705,15.1765,13.7285,1.448,1.1055
Oxford,quantile_10,50,300,10,20761,11435,21.939,14.9962,6.9428,1.463
Oxford,quantile_10,20,200,10,8754,25705,16.6739,14.1652,2.5086,1.1771
Oxford,quantile_10,20,400,8,5763,4809,22.5883,14.6274,7.961,1.5443
New York,original,20,300,5,17699,64986,10.241,3.8751,6.3659,2.6428
New York,original,10,200,6,9128,113109,9.4106,5.5916,3.819,1.683
New York,original,50,300,5,42779,64986,10.6185,3.7437,6.8747,2.8363
New York,original,20,200,6,17958,113109,10.5407,5.5542,4.9866,1.8978
New York,original,20,400,3,14603,32756,10.2102,2.1986,8.0116,4.644
New York,narrow_5k,20,300,2,17444,212303,8.5474,1.782,6.7654,4.7966
New York,narrow_5k,10,200,4,8997,279621,8.3028,3.4104,4.8924,2.4345
New York,narrow_5k,50,300,2,42846,212303,8.7569,1.7552,7.0017,4.9891
New York,narrow_5k,20,200,7,18332,280317,9.7034,3.7311,5.9723,2.6007
New York,narrow_5k,20,400,2,17444,155725,8.5474,0.9198,7.6276,9.2928
New York,wide_10k,20,300,4,23746,344584,7.1725,1.0223,6.1502,7.0157
New York,wide_10k,10,200,4,11955,433980,6.9762,2.2989,4.6773,3.0346
New York,wide_10k,50,300,4,58505,344584,7.1186,0.8338,6.2849,8.5379
New York,wide_10k,20,200,5,23891,434107,7.9164,2.3529,5.5635,3.3646
New York,wide_10k,20,400,1,21779,266482,6.846,0.2844,6.5616,24.0679
New York,log_1.5,20,300,9,12505,35395,13.5389,8.1388,5.4001,1.6635
New York,log_1.5,10,200,9,6602,66850,12.3145,9.7911,2.5234,1.2577
New York,log_1.5,50,300,9,30235,35395,13.7539,7.9702,5.7837,1.7257
New York,log_1.5,20,200,11,13351,68438,14.2129,10.0533,4.1596,1.4138
New York,log_1.5,20,400,6,11006,14715,12.6657,5.8878,6.7779,2.1512
New York,quantile_10,20,300,10,10257,18205,19.8463,12.6645,7.1818,1.5671
New York,quantile_10,10,200,10,5232,39135,16.4182,12.8016,3.6166,1.2825
New York,quantile_10,50,300,10,24587,18205,22.6241,14.1521,8.472,1.5986
New York,quantile_10,20,200,10,10257,39135,18.5434,13.047,5.4965,1.4213
New York,quantile_10,20,400,8,7542,7073,21.9308,11.6658,10.265,1.8799
"""

REPLY_REFERENCE = """study,metric,distance,n,bins,pairs,rate_pct,raw_same_bin_pct,raw_same_bin_pairs
Oxford,exact,same,1337,5,1341,0.14914243102162567,0.14847809948032664,1347
Oxford,exact,1,1337,5,2523,10.49932733899739,11.03202846975089,2529
Oxford,exact,2–5,1337,5,9169,10.187267116977381,10.937160252228745,9198
Oxford,exact,6–20,1337,5,30771,9.209168236059204,10.049321824907521,30818
Oxford,exact,21–50,1337,5,52473,8.804568943883154,9.441798437797676,52490
Oxford,exact,51+,1337,5,90031,6.142570110494249,6.163432595439349,90031
Oxford,pattern,same,1337,5,1341,12.15510812826249,12.323682256867112,1347
Oxford,pattern,1,1337,5,2523,29.46872834510633,31.356267299327797,2529
Oxford,pattern,2–5,1337,5,9169,29.145434678255704,31.11545988258317,9198
Oxford,pattern,6–20,1337,5,30771,28.158014249382607,30.193393471347914,30818
Oxford,pattern,21–50,1337,5,52473,27.987581055178705,29.451324061726044,52490
Oxford,pattern,51+,1337,5,90031,25.397527763570217,25.201319545489888,90031
Oxford,exact,near_same,1337,5,1341,0.14914243102162567,0.14847809948032664,1347
Oxford,exact,near_cross,1337,5,12833,9.995599628783895,10.725944349448158,12866
Oxford,pattern,near_same,1337,5,1341,12.15510812826249,12.323682256867112,1347
Oxford,pattern,near_cross,1337,5,12833,28.91435599288934,30.289134152028602,12866
New York,exact,same,1506,4,1798,0.7230255839822025,0.6704486848891181,1939
New York,exact,1,1506,4,4011,10.80141843105327,11.175921605226318,4286
New York,exact,2–5,1506,4,14607,11.010741036097505,11.321118611378978,15555
New York,exact,6–20,1506,4,49064,10.585388037328478,10.738602581560828,52139
New York,exact,21–50,1506,4,78642,9.705518894383694,9.502112805438177,81645
New York,exact,51+,1506,4,104239,5.414960808372082,4.894336594313666,104672
New York,pattern,same,1506,4,1771,31.05590062111801,36.08786610878661,1912
New York,pattern,1,1506,4,3984,38.99971519610344,41.58253111058934,4259
New York,pattern,2–5,1506,4,14522,38.60947985137141,39.89657401422107,15470
New York,pattern,6–20,1506,4,48905,38.648235206045634,39.03039630627164,51980
New York,pattern,21–50,1506,4,78075,37.8647115405371,35.15256913096031,81078
New York,pattern,51+,1506,4,102719,30.115604803637027,18.55223359702187,103152
New York,exact,near_same,1506,4,1798,0.7230255839822025,0.6704486848891181,1939
New York,exact,near_cross,1506,4,15105,12.177377422879923,11.792246707035396,16019
New York,pattern,near_same,1506,4,1771,31.05590062111801,36.08786610878661,1912
New York,pattern,near_cross,1506,4,14994,40.86552243390721,38.816947447824994,15908
New York GPT-6.2,exact,same,994,2,1288,0.6987577639751553,0.7272727272727273,1375
New York GPT-6.2,exact,1,994,2,2901,8.612027170615503,9.12010276172126,3114
New York GPT-6.2,exact,2–5,994,2,10727,8.937516547874989,9.391017287811659,11511
New York GPT-6.2,exact,6–20,994,2,35895,8.843220697332079,8.934152948530944,38392
New York GPT-6.2,exact,21–50,994,2,58270,7.786611820472578,7.784071543343126,61613
New York GPT-6.2,exact,51+,994,2,78936,3.4574821237469218,3.455983707327977,80527
New York GPT-6.2,pattern,same,994,2,1261,11.181601903251389,12.759643916913946,1348
New York GPT-6.2,pattern,1,994,2,2874,19.816964459950565,21.541950113378686,3087
New York GPT-6.2,pattern,2–5,994,2,10642,20.5884945125391,21.818659198319622,11426
New York GPT-6.2,pattern,6–20,994,2,35736,21.094103926077626,21.11526691601496,38233
New York GPT-6.2,pattern,21–50,994,2,57703,19.786075903133806,18.854634210267665,61046
New York GPT-6.2,pattern,51+,994,2,77421,11.115456183056411,9.914949627904623,79012
New York GPT-6.2,exact,near_same,994,2,1288,0.6987577639751553,0.7272727272727273,1375
New York GPT-6.2,exact,near_cross,994,2,11283,10.32976955503889,10.012442969722107,12055
New York GPT-6.2,pattern,near_same,994,2,1261,11.181601903251389,12.759643916913946,1348
New York GPT-6.2,pattern,near_cross,994,2,11172,23.227572545193347,21.274279973208305,11944
"""

PRIMARY = {
    ("Oxford", "all_pairs"): (9.89862868957212, 4.462536057989643),
    ("Oxford", "cross_response"): (10.799015665080598, 4.495049113336083),
    ("New York", "all_pairs"): (10.240963661683509, 3.8750751637418612),
    ("New York", "cross_response"): (11.356295811145575, 3.870435175235683),
}


def close(actual, expected, tol=1e-9):
    return actual is not None and math.isclose(actual, float(expected), rel_tol=0, abs_tol=tol)


def run(path):
    rows = load(path)
    ox = select(rows, "C011", kinds=("upvote",), formats=("abbr_1dp",), models=("gpt-6-2",))
    ny = select(rows, "C010", kinds=("heart",), formats=("exact_int",))
    ny62 = select(rows, "C010", kinds=("heart",), formats=("exact_int",), models=("gpt-6-2",))
    studies = {"Oxford": ox, "New York": ny, "New York GPT-6.2": ny62}
    checks = {}
    primary = {}
    for study, size in zip(studies, (1337, 1506, 994)):
        checks[f"population/{study}"] = len(studies[study]) == size
    for (study, scope), expected in PRIMARY.items():
        r = near_far(studies[study], LagConfig(scope=scope))
        checks[f"primary/{study}/{scope}"] = (
            r["bins"] == 5
            and close(r["near_pct"], expected[0])
            and close(r["far_pct"], expected[1])
        )
        primary[f"{study}/{scope}"] = {
            k: r[k] for k in ("n", "bins", "near_pct", "far_pct", "difference_pp", "ratio")
        }
    results = {}
    for study in ("Oxford", "New York"):
        for r in sensitivity(studies[study]):
            c = r["config"]
            key = (study, c["magnitude_scheme"], c["near_max"], c["far_min"])
            results[key] = r
    for e in csv.DictReader(StringIO(SENSITIVITY_REFERENCE)):
        key = (e["study"], e["scheme"], int(e["near_max"]), int(e["far_min"]))
        r = results[key]
        checks["sensitivity/" + "/".join(map(str, key))] = (
            r["bins"] == int(e["bins"])
            and r["bands"][0]["pairs"] == int(e["near_pairs"])
            and r["bands"][1]["pairs"] == int(e["far_pairs"])
            and all(
                close(r[k], e[k], 0.000051)
                for k in ("near_pct", "far_pct", "difference_pp", "ratio")
            )
        )
    results = {}
    for study, obs in studies.items():
        for metric in ("exact", "decimal_digit" if study == "Oxford" else "integer_suffix"):
            c = LagConfig(distance="reply", metric=metric)
            for r in (lag_profile(obs, c), within_near(obs, replace(c, distance="counter"))):
                for band in r["bands"]:
                    results[
                        (study, "exact" if metric == "exact" else "pattern", band["distance"])
                    ] = (r, band)
    for e in csv.DictReader(StringIO(REPLY_REFERENCE)):
        key = (e["study"], e["metric"], e["distance"])
        r, b = results[key]
        checks["reply/" + "/".join(key)] = (
            r["n"] == int(e["n"])
            and r["bins"] == int(e["bins"])
            and b["pairs"] == int(e["pairs"])
            and b["raw_same_bin_pairs"] == int(e["raw_same_bin_pairs"])
            and close(b["rate_pct"], e["rate_pct"])
            and close(b["raw_same_bin_pct"], e["raw_same_bin_pct"])
        )
    failed = [k for k, passed in checks.items() if not passed]
    print(
        json.dumps(
            dict(
                checks_passed=len(checks) - len(failed),
                checks_total=len(checks),
                failed=failed,
                primary=primary,
                sensitivity_checks=sum(k.startswith("sensitivity/") for k in checks),
                reply_distance_checks=sum(k.startswith("reply/") for k in checks),
            ),
            indent=2,
            allow_nan=False,
        )
    )
    return not failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    raise SystemExit(0 if run(parser.parse_args().csv.expanduser()) else 1)
