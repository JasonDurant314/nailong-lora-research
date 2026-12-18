"""Package progressive caption sampling and a matched shuffled control."""

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "progressive"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replace_once(source, before, after):
    assert source.count(before) == 1, before
    return source.replace(before, after)


def main():
    OUT.mkdir(exist_ok=True)
    plan = read(ROOT / "curriculum/plan.json")
    plan["schedule"] = [
        dict(first_step=1, last_step=300, detailed=0.5, short=0.2, name_only=0.3),
        dict(first_step=301, last_step=600, detailed=0.3, short=0.3, name_only=0.4),
        dict(first_step=601, last_step=1200, detailed=0.1, short=0.3, name_only=0.6),
    ]
    plan["comparison"] = dict(detailed_per_image=10, short_per_image=11, name_only_per_image=19)
    plan["evaluation"]["primary"] = "Blinded fidelity on final fully denoised name-only generations."
    plan["evaluation"]["training_endpoint"] = 1200
    plan["evaluation"]["only_final_adapters"] = True
    plan["historical_references"] = ["baseline25", "old-staged", "old-shuffled"]
    plan["checkpoints"] = [300, 600, 1200]
    trainer = (ROOT / "curriculum/trainer.py").read_text(encoding="utf-8")
    before = '''    curriculum_order = {}
    for name in sorted(curriculum_records):
        order = ["detailed"] * 10 + ["short"] * 10 + ["name_only"] * 20
        random.Random("20261205-" + name).shuffle(order)
        curriculum_order[name] = order'''
    after = '''    curriculum_order = {}
    for name in sorted(curriculum_records):
        sections = [
            ["detailed"] * 5 + ["short"] * 2 + ["name_only"] * 3,
            ["detailed"] * 3 + ["short"] * 3 + ["name_only"] * 4,
            ["detailed"] * 2 + ["short"] * 6 + ["name_only"] * 12,
        ]
        if curriculum_mode == "progressive":
            for phase, section in enumerate(sections):
                random.Random("20261205-progressive-" + name + str(phase)).shuffle(section)
            order = sum(sections, [])
        else:
            order = sum(sections, [])
            random.Random("20261205-progressive-" + name).shuffle(order)
        curriculum_order[name] = order
    curriculum_counts = {
        name: {"detailed": 0, "short": 0, "name_only": 0} for name in curriculum_records
    }'''
    trainer = replace_once(trainer, before, after)
    before = '''                if curriculum_mode == "staged":
                    field = "detailed" if global_step < 300 else "short" if global_step < 600 else "name_only"
                else:
                    field = curriculum_order[name][occurrence]'''
    trainer = replace_once(trainer, before, '''                field = curriculum_order[name][occurrence]
                curriculum_counts[name][field] += 1''')
    before = '    Path(args.output_dir, "exposures.json").write_text(json.dumps(curriculum_seen, indent=2))'
    trainer = replace_once(trainer, before, before + '''
    if any(counts != {"detailed": 10, "short": 11, "name_only": 19} for counts in curriculum_counts.values()):
        raise RuntimeError(f"Incorrect caption exposure: {curriculum_counts}")
    Path(args.output_dir, "caption_counts.json").write_text(json.dumps(curriculum_counts, indent=2))''')
    compile(trainer, "trainer.py", "exec")
    (OUT / "trainer.py").write_text(trainer, encoding="utf-8")
    plan["trainer_sha256"] = hashlib.sha256((OUT / "trainer.py").read_bytes()).hexdigest()

    runner = (ROOT / "run_curriculum.py").read_text(encoding="utf-8")
    runner = replace_once(runner, 'for mode in ("staged", "shuffled"):', 'for mode in ("progressive", "shuffled"):')
    before = '''    columns = [("baseline25", ROOT / "baseline")] + [
        (f"{mode}-{step}", ROOT / f"results/{mode}/lora/checkpoint-{step}")
        for mode in ("staged", "shuffled") for step in plan["checkpoints"]
    ]'''
    runner = replace_once(runner, before, '''    columns = [
        (label, ROOT / "references" / label)
        for label in ("baseline25", "old-staged", "old-shuffled")
    ] + [
        (mode, ROOT / "results" / mode / "lora") for mode in ("progressive", "shuffled")
    ]''')
    runner = replace_once(runner, "assert len(rows) == 168", "assert len(rows) == 120")
    compile(runner, "run_curriculum.py", "exec")
    (OUT / "run_curriculum.py").write_text(runner, encoding="utf-8")
    (OUT / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    downloader = (ROOT / "download_base.py").read_text(encoding="utf-8")
    downloader = replace_once(downloader, "HOST = 'https://huggingface.co'", "HOST = 'https://hf-mirror.com'")
    downloader = replace_once(downloader, "block = 128 * 1024**2", "block = 32 * 1024**2")
    downloader = replace_once(downloader, "range(4)", "range(12)")
    downloader = replace_once(downloader, "{attempt+1}/4", "{attempt+1}/12")
    downloader = replace_once(downloader, '''        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            for item in items:
                fetch_file(item, pool)''', '''        with concurrent.futures.ThreadPoolExecutor(24) as pool:
            with concurrent.futures.ThreadPoolExecutor(6) as files:
                jobs = [files.submit(fetch_file, item, pool) for item in items]
                for job in jobs:
                    job.result()''')
    (OUT / "download_base.py").write_text(downloader, encoding="utf-8")
    with zipfile.ZipFile(OUT / "input.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in ("trainer.py", "run_curriculum.py", "plan.json", "download_base.py"):
            bundle.write(OUT / name, name)
        bundle.write(ROOT / "requirements.txt", "requirements.txt")
        metadata = ROOT / "curated-followup/caption-curriculum/metadata.jsonl"
        bundle.write(metadata, "metadata.jsonl")
        records = [json.loads(line) for line in metadata.read_bytes().splitlines()]
        for row in records:
            bundle.write(ROOT / "curated-pilot/data" / row["file_name"], "data/" + row["file_name"])
        bundle.writestr("data/metadata.jsonl", "".join(
            json.dumps(dict(file_name=row["file_name"], text=row["name_only"]), ensure_ascii=False) + "\n"
            for row in records
        ))
        for label, path in {
            "baseline25": ROOT / "curated-followup/caption-25/lora",
            "old-staged": ROOT / "curriculum/results/staged/lora",
            "old-shuffled": ROOT / "curriculum/results/shuffled/lora",
        }.items():
            bundle.write(path / "pytorch_lora_weights.safetensors",
                         f"references/{label}/pytorch_lora_weights.safetensors")
    print("Prepared two matched 1200-step runs and 120 final-generation cases.")


if __name__ == "__main__":
    main()
