"""Prepare and run the locked Nailong dataset-size experiment."""

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
WEIGHTS = "pytorch_lora_weights.safetensors"
NAME = "奶龙"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(destination):
    from identity_workflow import TRAINER_SHA, replace_once, text_trainer
    from pilot import REVISION
    from revise_pilot import OLD, named_caption

    dataset = ROOT.parent / "nailong-dataset"
    source = read_json(dataset / "experiment.json")
    pilot = ROOT / "curated-followup"
    followup = read_json(pilot / "plan.json")
    selected = followup["active_configuration"]
    settings = read_json(pilot / "caption-25/settings.json")
    command = read_json(pilot / "caption-25/train_command.json")
    steps = int(command[command.index("--max_train_steps") + 1])
    interval = int(command[command.index("--checkpointing_steps") + 1])
    assert settings["text_lr"] == selected["text_encoder_learning_rate"]
    rows = list(csv.DictReader((dataset / "manifest.csv").open(encoding="utf-8-sig")))
    images = {row["id"]: row for row in rows if row["split"] == "train"}
    nailong_refs = [row for row in rows if row["split"] == "reference_nailong"]
    assert len(images) == 60 and len({row["source_item"] for row in images.values()}) == 60
    assert {row["source_group"] for row in images.values()}.isdisjoint(
        row["source_group"] for row in nailong_refs
    )
    pilot_captions = {
        Path(entry["file_name"]).stem: entry["text"]
        for entry in map(json.loads, (pilot / selected["metadata"]).read_bytes().splitlines())
    }
    img_dir = destination / "pool"
    img_dir.mkdir(parents=True, exist_ok=True)
    for image_id, row in images.items():
        original = dataset / row["processed"]
        filename = original.name
        shutil.copyfile(original, img_dir / filename)
        row["processed_sha256"] = digest(original)
        assert row["caption"].startswith(OLD)
        caption = named_caption(row["caption"][len(OLD):])
        row["text"] = [caption] * 2 + [NAME] * 6
        if image_id in pilot_captions:
            assert row["text"] == pilot_captions[image_id], image_id
            assert digest(ROOT / "curated-pilot/data" / filename) == row["processed_sha256"]

    runs = source["training_runs"]
    assert len(runs) == 9
    for repetition in (1, 2, 3):
        small, medium, large = [run for run in runs if run["repetition"] == repetition]
        a, b, c = [set(run["image_ids"]) for run in (small, medium, large)]
        assert (len(a), len(b), len(c)) == (10, 30, 60) and a < b < c == set(images)
        assert len({run["train_seed"] for run in (small, medium, large)}) == 1

    prompts = [{"id": "ID", "test": "identity", "text": NAME, "checks": []}]
    for prompt in source["prompts"]:
        prefix = "a nlchar cartoon character"
        assert prompt["text"].startswith(prefix)
        prompts.append({**prompt, "text": NAME + prompt["text"][len(prefix):]})
    fresh = random.Random(202612044501).sample(range(2**32), 35)
    prior = {seed for key in ("development_seeds", "fresh_seeds") for seed in followup[key]}
    prior.update(seed for seeds in source["generation_seeds"].values() for seed in seeds)
    for manifest in ROOT.rglob("manifest.csv"):
        with manifest.open(encoding="utf-8-sig", newline="") as handle:
            for entry in csv.DictReader(handle):
                for field in ("seed", "generation_seed"):
                    if (entry.get(field) or "").isdigit():
                        prior.add(int(entry[field]))
    assert prior.isdisjoint(fresh)
    seed_groups = {"identity": fresh[:20], "basic": fresh[20:30], "novel": fresh[30:]}
    cases = [
        {**prompt, "seed": seed}
        for prompt in prompts
        for seed in seed_groups[prompt["test"]]
    ]
    assert len(cases) == 60

    upstream = ROOT.parent.parent / "实验工具与早期素材/nailong-baseline-trainer.py"
    assert digest(upstream) == TRAINER_SHA
    trainer = text_trainer(upstream.read_text(encoding="utf-8"), settings["text_lr"], settings["text_rank"])
    trainer = replace_once(trainer, "accelerator.save_state(save_path)",
                           "Path(save_path).mkdir(parents=True, exist_ok=True)")
    compile(trainer, "trainer.py", "exec")
    trainer_path = destination / "trainer.py"
    trainer_path.write_bytes(trainer.encode("utf-8"))
    training_flags = command[2:]
    for flag in ("--pretrained_model_name_or_path", "--train_data_dir", "--output_dir", "--seed"):
        idx = training_flags.index(flag)
        del training_flags[idx:idx + 2]
    plan = dict(
        base=source["base"], base_revision=REVISION, cfg=selected["cfg"], settings=settings,
        steps=steps, checkpoints=list(range(interval, steps + 1, interval)),
        caption_probability=selected["descriptive_caption_probability"],
        pilot_adapter_sha256=digest(pilot / selected["weights"]), trainer_sha256=digest(trainer_path),
        upstream_trainer_sha256=TRAINER_SHA, training_flags=training_flags, resolution=source["resolution"],
        sampler=source["sampler"], inference_steps=source["inference_steps"],
        negative_prompt=source["negative_prompt"], lora_scale=source["lora_scale"],
        primary="Mean blinded fidelity on the literal name-only prompt, per trained model.",
        runs=runs, cases=cases, images=images,
    )
    write_json(destination / "plan.json", plan)
    with zipfile.ZipFile(destination.parent / "nailong-formal-input.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(__file__, "formal.py")
        for path in [trainer_path, destination / "plan.json", *sorted(img_dir.glob("*.png"))]:
            bundle.write(path, path.relative_to(destination).as_posix())
    print(f"Locked {len(runs)} training runs and {(len(runs) + 1) * len(cases)} generation jobs.")


def set_stage(output, stage):
    (output / "stage").write_text(stage + "\n", encoding="utf-8")
    print(stage, flush=True)


def train(plan, output, pool, base):
    from transformers import CLIPTokenizer

    trainer = ROOT / "trainer.py"
    assert digest(trainer) == plan["trainer_sha256"]
    for image_id, entry in plan["images"].items():
        assert digest(pool / f"{image_id}.png") == entry["processed_sha256"]
    tokenizer = CLIPTokenizer.from_pretrained(base / "tokenizer", local_files_only=True)
    lengths = [len(tokenizer.encode(entry["text"][0])) for entry in plan["images"].values()]
    assert max(lengths) <= tokenizer.model_max_length
    print(f"Longest caption: {max(lengths)} tokens", flush=True)
    for run in plan["runs"]:
        run_id = run["run_id"]
        set_stage(output, f"training:{run_id}")
        folder = output / run_id
        data = folder / "data"
        data.mkdir(parents=True, exist_ok=True)
        adapters = folder / "lora"
        if (folder / "training_time.json").is_file() and (adapters / WEIGHTS).is_file():
            continue
        records = []
        for image_id in run["image_ids"]:
            source = pool / f"{image_id}.png"
            target = data / source.name
            if not target.exists():
                target.hardlink_to(source)
            assert target.samefile(source)
            records.append(dict(file_name=source.name, text=plan["images"][image_id]["text"]))
        (data / "metadata.jsonl").write_text(
            "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in records), encoding="utf-8"
        )
        command = [
            sys.executable, str(trainer), *plan["training_flags"],
            "--pretrained_model_name_or_path", str(base), "--train_data_dir", str(data),
            "--output_dir", str(adapters), "--seed", str(run["train_seed"]),
        ]
        write_json(folder / "train_command.json", command)
        start = perf_counter()
        with (folder / "training.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        for step in plan["checkpoints"]:
            assert (adapters / f"checkpoint-{step}" / WEIGHTS).is_file()
        assert (adapters / WEIGHTS).is_file()
        write_json(folder / "training_time.json", {"wall_seconds": perf_counter() - start})


def generate(plan, output, base):
    import torch
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from PIL import Image

    pipe = StableDiffusionPipeline.from_pretrained(
        base, variant="fp16", torch_dtype=torch.float16, use_safetensors=True,
        safety_checker=None, requires_safety_checker=False, local_files_only=True,
    ).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    original = output / "images"
    original.mkdir(exist_ok=True)
    rows = []
    for run_id in ["base", *(run["run_id"] for run in plan["runs"])]:
        set_stage(output, f"generation:{run_id}")
        if run_id != "base":
            pipe.load_lora_weights(output / run_id / "lora", weight_name=WEIGHTS, adapter_name="formal")
            pipe.set_adapters("formal", adapter_weights=plan["lora_scale"])
        for case in plan["cases"]:
            seed = case["seed"]
            filename = f"{run_id}_{case['id']}_{seed}.png"
            target = original / filename
            if target.is_file():
                with Image.open(target) as image:
                    image.verify()
            else:
                result = pipe(
                    case["text"], negative_prompt=plan["negative_prompt"], guidance_scale=plan["cfg"],
                    height=plan["resolution"], width=plan["resolution"],
                    num_inference_steps=plan["inference_steps"],
                    generator=torch.Generator(device="cuda").manual_seed(seed),
                )
                temp = target.with_suffix(".partial")
                result.images[0].save(temp, format="PNG")
                temp.replace(target)
            rows.append({"run_id": run_id, "prompt_id": case["id"], "seed": seed, "file": filename})
        if run_id != "base":
            pipe.unload_lora_weights()
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(base, stage):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available.")
    plan = read_json(ROOT / "plan.json")
    revision = (base.parent / "logs/base_revision.txt").read_text().strip()
    assert revision == plan["base_revision"]
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    write_json(output / "environment.json", {
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "packages": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
    })
    try:
        if stage in ("all", "train"):
            train(plan, output, ROOT / "pool", base)
        if stage in ("all", "generate"):
            generate(plan, output, base)
        set_stage(output, "complete" if stage != "train" else "trained")
    except Exception:
        previous = (output / "stage").read_text().strip() if (output / "stage").exists() else "setup"
        set_stage(output, f"failed:{previous}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "all", "train", "generate"])
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(ROOT / "formal")
    else:
        if args.base is None:
            parser.error("--base is required for GPU stages")
        run(args.base.resolve(), args.stage)
