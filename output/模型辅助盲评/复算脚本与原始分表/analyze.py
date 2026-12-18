import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import statistics
import zipfile

import numpy as np

ROOT = Path.cwd()
WORK = Path(__file__).resolve().parent
OUT = ROOT / "output/模型辅助盲评"
FACTOR = {"fidelity": 5, "quality": 5, "naiwa": 5, "failure": 2, "checks": 2}


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def alpha(observed, ordinal):
    marginal = observed.sum(axis=0)
    total = marginal.sum()
    if total < 2:
        return None
    expected = (np.outer(marginal, marginal) - np.diag(marginal)) / (total - 1)
    if ordinal:
        midpoints = np.cumsum(marginal) - marginal / 2
        distance = np.subtract.outer(midpoints, midpoints) ** 2
    else:
        distance = 1 - np.eye(len(marginal))
    denominator = (expected * distance).sum()
    return float(1 - (observed * distance).sum() / denominator) if denominator else None


def unit_matrix(scores, levels, ordinal):
    counts = np.bincount(np.array(scores, dtype=int) - int(ordinal), minlength=levels)
    return (np.outer(counts, counts) - np.diag(counts)) / (len(scores)-1)


def agreement(data, k, ordinal, intervals):
    # Each outer element is one image. Its units are either a single scale or
    # multiple prompt checks, which stay together when resampling the image.
    matrices = []
    n_units = 0
    pairs = []
    for units in data:
        combined = np.zeros((k, k))
        for scores in units:
            if len(scores) < 2:
                continue
            combined += unit_matrix(scores, k, ordinal)
            n_units += 1
            for i, left in enumerate(scores):
                pairs.extend(abs(left - right) for right in scores[i+1:])
        if combined.any():
            matrices.append(combined)
    if not matrices:
        return dict(images=0, units=0, alpha=None, ci=None, pairs=0, exact=None, within_one=None)
    point = alpha(np.sum(matrices, axis=0), ordinal)
    ci = None
    if intervals and point is not None:
        rng = np.random.default_rng(11407)
        stack = np.array(matrices)
        boot = [alpha(stack[rng.integers(len(stack), size=len(stack))].sum(axis=0), ordinal) for _ in range(5000)]
        finite = [x for x in boot if x is not None]
        ci = [float(x) for x in np.quantile(finite,[.025,.975])] if finite else None
    return dict(images=len(matrices), units=n_units, alpha=point, ci=ci, pairs=len(pairs),
                exact=pairs.count(0)/len(pairs), within_one=sum(x<=1 for x in pairs)/len(pairs) if ordinal else None)


def get_reliability(records, ids, intervals=False):
    result = {}
    for name, k in FACTOR.items():
        data = []
        for code in ids:
            scores = records[code]
            if name == "checks":
                data.append([list(values) for values in zip(*(r["checks"] for r in scores), strict=True)])
            else:
                data.append([[r[name] for r in scores if r[name] is not None]])
        result[name] = agreement(data,k,k==5,intervals)
    return result


def human():
    mapping = {r["image_id"]:r for r in load_csv(ROOT / "output/人工盲评_当前主配置/组织者保留/匿名映射.csv")}
    records = defaultdict(list)
    for path in sorted((ROOT / "人工测评").iterdir()):
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                members = [f for f in archive.namelist() if f.endswith(".csv")]
                assert len(members) == 1
                content = archive.read(members[0]).decode("utf-8-sig")
        elif path.suffix == ".csv":
            content = path.read_text(encoding="utf-8-sig")
        else:
            continue
        for row in csv.DictReader(io.StringIO(content)):
            assert row["round1_complete"] == row["round2_complete"] == "1"
            records[row["image_id"]].append(dict(rater=row["rater_id"],fidelity=int(row["fidelity"]),quality=int(row["quality"]),
                failure=int(row["failure_flag"]),naiwa=int(row["naiwa_similarity"]) if row["naiwa_similarity"] else None,
                checks=[int(row[f"check_{i}_score"]) for i in (1,2,3) if row[f"check_{i}"]]))
    assert set(records) == set(mapping) and len(records) == 40
    assert all({r["rater"] for r in ratings} == {"1","2","3","4"} and len(ratings)==4 for ratings in records.values())
    disagreements = []
    for code, group in sorted(records.items()):
        view = {"image_id":code,"prompt_id":mapping[code]["prompt_id"]}
        for field in ("fidelity", "quality", "naiwa", "failure"):
            ordered = sorted(group,key=lambda r:r["rater"])
            for r in ordered:
                view[f"{field}_rater_{r['rater']}"] = r[field]
            scores = [r[field] for r in ordered if r[field] is not None]
            view[f"{field}_range"] = max(scores)-min(scores) if scores else ""
        disagreements.append(view)
    write_csv(OUT/"真人逐图评分分歧.csv",disagreements)
    return {"all": get_reliability(records,sorted(records),True), "identity":get_reliability(records,[k for k,r in mapping.items() if r["prompt_id"]=="ID"],True)}


def aggregate(ids, records):
    ratings = [records[code] for code in ids]
    result = dict(images=len(ids), rater_records=sum(map(len,ratings)))
    for key in ("fidelity", "quality", "naiwa"):
        means = [statistics.mean(valid) for rs in ratings if (valid:=[r[key] for r in rs if r[key] is not None])]
        result[key] = dict(images=len(means), mean=statistics.mean(means) if means else None,
                           sd=statistics.stdev(means) if len(means)>1 else None,
                           at_least_4=sum(x>=4 for x in means))
    result["naiwa_fewer_than_three"] = sum(sum(r["naiwa"] is not None for r in rs)<3 for rs in ratings)
    result["failure_any"] = sum(any(r["failure"] for r in rs) for rs in ratings)
    result["failure_all"] = sum(all(r["failure"] for r in rs) for rs in ratings)
    result["failure_rating_count"] = sum(r["failure"] for rs in ratings for r in rs)
    requirements = [checks for rs in ratings for r in rs if (checks := r["checks"])]
    result["checks_total"] = 3*len(requirements)
    result["checks_passed"] = sum(sum(req) for req in requirements)
    if requirements:
        result["check_pass_by_item"] = [sum(x) for x in zip(*requirements,strict=True)]
        result["checks_all_pass"] = sum(all(x) for x in requirements)
    return result


def model():
    mapping = {r["image_id"]:r for r in load_csv(ROOT / "output/正式实验_四人盲评/组织者保留/匿名映射与评分分配.csv")}
    records = defaultdict(list)
    wide = []
    for agent in "abc":
        round1 = load_csv(WORK/f"{agent}-r1.csv")
        round2 = load_csv(WORK/f"{agent}-r2.csv")
        by_id = {r["image_id"]:r for r in round2}
        assert len(round1) == len(round2) == len(by_id)==180
        assert {r["image_id"] for r in round1} == set(by_id) == set(mapping)
        for row in round1:
            code = row["image_id"]
            rg = by_id[code]
            levels = ("1","2","3","4","5")
            assert row["fidelity"] in levels and row["quality"] in levels and row["failure"] in ("0","1")
            assert row["failure"] == "0" or row["failure_reason"].strip()
            if mapping[code]["prompt_id"] == "ID":
                assert not row["checks"]
            else:
                assert len(row["checks"])==3 and set(row["checks"])<={"0","1"}
            assert rg["applicable"] in ("0","1")
            if rg["applicable"] == "1":
                assert rg["naiwa"] in levels
            else:
                assert not rg["naiwa"] and rg["missing_reason"].strip()
            wide.append(dict(agent_rater=agent,**row,**{k:v for k,v in rg.items() if k!="image_id"}))
            records[code].append(dict(fidelity=int(row["fidelity"]),quality=int(row["quality"]),failure=int(row["failure"]),
                naiwa=int(rg["naiwa"]) if rg["applicable"] == "1" else None,checks=list(map(int,row["checks"]))))
    identity = [code for code,r in mapping.items() if r["prompt_id"]=="ID"]
    all_by_run = {}
    for run in sorted({r["run_id"] for r in mapping.values()}):
        all_by_run[run]={}
        for task in ("ID","N01","N02","N03","N04"):
            ids=[code for code,r in mapping.items() if r["run_id"]==run and r["prompt_id"]==task]
            all_by_run[run][task]=aggregate(ids,records)
    prompt_by_size = {}
    for size in ("0","10","30","60"):
        key="base" if size=="0" else size
        prompt_by_size[key] = {}
        for task in ("ID","N01","N02","N03","N04"):
            ids=[code for code,r in mapping.items() if (r["run_id"]=="base" if size=="0" else r["dataset_size"]==size) and r["prompt_id"]==task]
            assert len(ids)==((10 if task=="ID" else 2)*(1 if size=="0" else 3)), (size,task,len(ids))
            prompt_by_size[key][task]=aggregate(ids,records)
    report=dict(all=aggregate(list(mapping),records), by_run=all_by_run, by_size=prompt_by_size, agreement=get_reliability(records,list(mapping)),
                identity_agreement=get_reliability(records,identity),
                trained_identity_agreement=get_reliability(records,[code for code in identity if mapping[code]["run_id"]!="base"]),
                checks_by_task={task:get_reliability(records,[code for code,r in mapping.items() if r["prompt_id"]==task])["checks"] for task in ("N01","N02","N03","N04")})
    write_csv(OUT/"模型逐图原始评分.csv",wide)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("human","model"))
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    prefix="真人评分一致性" if args.mode=="human" else "模型盲评统计"
    result = (human if args.mode=="human" else model)()
    (OUT/f"{prefix}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result if args.mode=="human" else {"all":result["all"], "agreement":result["agreement"]},indent=2))


if __name__ == "__main__":
    main()
