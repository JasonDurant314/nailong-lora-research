"""Run continuous staged-caption training and an equal-exposure shuffled control."""

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import zipfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
WEIGHTS = "pytorch_lora_weights.safetensors"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare():
    source = ROOT / "curated-followup/caption-curriculum"
    target = ROOT / "curriculum"
    target.mkdir(exist_ok=True)
    plan = read(source / "plan.draft.json")
    plan["status"] = "locked"
    plan["base_revision"] = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
    metadata = [json.loads(line) for line in (source / "metadata.jsonl").read_bytes().splitlines()]
    assert len(metadata) == 30
    trainer = (ROOT / "formal/trainer.py").read_text(encoding="utf-8")
    before = '            with accelerator.accumulate(unet, text_encoder):'
    after = '''            captions = []
            for name in batch["image_names"]:
                entry = curriculum_records[name]
                occurrence = curriculum_seen[name]
                curriculum_seen[name] += 1
                if curriculum_mode == "staged":
                    field = "detailed" if global_step < 300 else "short" if global_step < 600 else "name_only"
                else:
                    field = curriculum_order[name][occurrence]
                captions.append(entry[field])
            batch["input_ids"] = tokenizer(
                captions, max_length=tokenizer.model_max_length, padding="max_length",
                truncation=True, return_tensors="pt"
            ).input_ids.to(accelerator.device)
            with accelerator.accumulate(unet, text_encoder):'''
    # Caption selection happens after the loader yields a batch, so loader
    # lookahead cannot move the curriculum boundary by one update.
    assert trainer.count(before) == 1
    trainer = trainer.replace(before, after)
    before = 'return {"pixel_values": pixel_values, "input_ids": input_ids}'
    assert trainer.count(before) == 1
    trainer = trainer.replace(before, 'return {"pixel_values": pixel_values, "input_ids": input_ids, '
                              '"image_names": [Path(e[image_column].filename).name for e in examples]}')
    before = "    # Preprocessing the datasets.\n    # We need to tokenize input captions"
    after = '''    import json
    curriculum_mode = os.environ["CAPTION_ORDER"]
    curriculum_records = {
        row["file_name"]: row
        for row in map(json.loads, Path(os.environ["CAPTION_METADATA"]).read_bytes().splitlines())
    }
    curriculum_seen = {name: 0 for name in curriculum_records}
    curriculum_order = {}
    for name in sorted(curriculum_records):
        order = ["detailed"] * 10 + ["short"] * 10 + ["name_only"] * 20
        random.Random("20261205-" + name).shuffle(order)
        curriculum_order[name] = order
    # Preprocessing the datasets.
    # We need to tokenize input captions'''
    assert trainer.count(before) == 1
    trainer = trainer.replace(before, after)
    before = "if global_step % args.checkpointing_steps == 0:"
    assert trainer.count(before) == 1
    trainer = trainer.replace(before, "if global_step in (300, 600, 1200):")
    before = '    # End of training'
    # Record and verify that each image appeared exactly forty times.
    position = '    accelerator.end_training()'
    assert trainer.count(position) == 1
    trainer = trainer.replace(position, '''    if set(curriculum_seen.values()) != {40}:
        raise RuntimeError(f"Unequal image exposure: {curriculum_seen}")
    Path(args.output_dir, "exposures.json").write_text(json.dumps(curriculum_seen, indent=2))
    accelerator.end_training()''')
    compile(trainer, "trainer.py", "exec")
    (target / "trainer.py").write_text(trainer, encoding="utf-8")
    (target / "metadata.jsonl").write_bytes((source / "metadata.jsonl").read_bytes())
    prior = read(ROOT / "curated-followup/plan.json")
    plan["identity_seeds"] = prior["development_seeds"][:8] + prior["fresh_seeds"][:8]
    plan["training_flags"] = read(ROOT / "formal/plan.json")["training_flags"]
    plan["trainer_sha256"] = hashlib.sha256((target / "trainer.py").read_bytes()).hexdigest()
    plan["image_sha256"] = {
        row["file_name"]: hashlib.sha256((ROOT / "curated-pilot/data" / row["file_name"]).read_bytes()).hexdigest()
        for row in metadata
    }
    write(target / "plan.json", plan)
    with zipfile.ZipFile(target / "input.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(__file__, "run_curriculum.py")
        for path in (target / "trainer.py", target / "metadata.jsonl", target / "plan.json",
                     ROOT / "download_base.py", ROOT / "requirements.txt"):
            archive.write(path, path.name)
        archive.write(ROOT / "curated-followup/caption-25/lora" / WEIGHTS, "baseline/" + WEIGHTS)
        for name in plan["image_sha256"]:
            archive.write(ROOT / "curated-pilot/data" / name, "data/" + name)
        archive.writestr("data/metadata.jsonl", "".join(
            json.dumps(dict(file_name=row["file_name"], text=row["name_only"]), ensure_ascii=False) + "\n"
            for row in metadata
        ))
    print("Prepared paired runs, each with 1200 updates and 40 exposures per image.")


def stage(value):
    (ROOT / "stage").write_text(value + "\n", encoding="utf-8")
    print(value, flush=True)


def train(plan):
    import os
    from transformers import CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(ROOT / "sd15/tokenizer")
    records = [json.loads(line) for line in (ROOT / "metadata.jsonl").read_bytes().splitlines()]
    longest = max(len(tokenizer.encode(row[field])) for row in records
                  for field in ("detailed", "short", "name_only"))
    assert longest <= tokenizer.model_max_length, longest
    print(f"Longest caption: {longest} tokens", flush=True)
    assert hashlib.sha256((ROOT / "trainer.py").read_bytes()).hexdigest() == plan["trainer_sha256"]
    for name, digest in plan["image_sha256"].items():
        assert hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest() == digest
    for mode in ("progressive", "shuffled"):
        stage("training:" + mode)
        folder = ROOT / "results" / mode
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "training_time.json").is_file():
            continue
        flags = plan["training_flags"].copy()
        flags[flags.index("--checkpointing_steps") + 1] = "300"
        command = [sys.executable, str(ROOT / "trainer.py"), *flags,
                   "--train_data_dir", str(ROOT / "data"),
                   "--pretrained_model_name_or_path", str(ROOT / "sd15"),
                   "--output_dir", str(folder / "lora"), "--seed", str(plan["train_seed"])]
        write(folder / "command.json", command)
        start = perf_counter()
        environment = {**os.environ, "CAPTION_ORDER": mode, "CAPTION_METADATA": str(ROOT / "metadata.jsonl")}
        with (folder / "training.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        assert set(read(folder / "lora/exposures.json").values()) == {40}
        for step in plan["checkpoints"]:
            assert (folder / f"lora/checkpoint-{step}" / WEIGHTS).is_file()
        write(folder / "training_time.json", {"wall_seconds": perf_counter() - start})


def generate(plan):
    import torch
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        ROOT / "sd15", variant="fp16", torch_dtype=torch.float16, use_safetensors=True,
        safety_checker=None, requires_safety_checker=False,
    ).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    columns = [
        (label, ROOT / "references" / label)
        for label in ("baseline25", "old-staged", "old-shuffled")
    ] + [
        (mode, ROOT / "results" / mode / "lora") for mode in ("progressive", "shuffled")
    ]
    cases = [("ID", "奶龙", seed) for seed in plan["identity_seeds"]]
    for prompt_id, text in [
        ("BALL", "奶龙, holding a red ball, full body"),
        ("HAT", "奶龙, wearing a blue hat, full body"),
        ("BOOK", "奶龙, sitting and reading an open book"),
        ("SNOW", "奶龙, standing in a snowy field, full body"),
    ]:
        cases.extend((prompt_id, text, seed) for seed in plan["identity_seeds"][:2])
    images = ROOT / "results/images"
    images.mkdir(exist_ok=True)
    rows = []
    for label, adapter in columns:
        stage("generation:" + label)
        pipe.load_lora_weights(adapter, weight_name=WEIGHTS, adapter_name="trial")
        pipe.set_adapters("trial", adapter_weights=1.0)
        for prompt_id, text, seed in cases:
            filename = f"{label}_{prompt_id}_{seed}.png"
            target = images / filename
            if not target.is_file():
                result = pipe(text, negative_prompt="", num_inference_steps=30, guidance_scale=7.5,
                              height=512, width=512, generator=torch.Generator("cuda").manual_seed(seed))
                temporary = target.with_suffix(".partial")
                result.images[0].save(temporary, format="PNG")
                temporary.replace(target)
            rows.append(dict(group=label, prompt_id=prompt_id, text=text, seed=seed, file=filename))
        pipe.unload_lora_weights()
    assert len(rows) == 120
    with (ROOT / "results/manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "run"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        try:
            plan = read(ROOT / "plan.json")
            train(plan)
            generate(plan)
            stage("complete")
        except Exception:
            stage("failed:" + (ROOT / "stage").read_text().strip())
            raise
