"""Run TRACER on an image or a directory of images."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Iterable, List

import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from transformers import AutoProcessor
from tqdm import tqdm

from model.TRACER import TRACER
from model.Logical_Expert.configuration_qwen3_vl import LogicalExpertConfig

ROOT = Path(__file__).resolve().parent
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MASK_DIRECTORIES = {"mask", "masks", "binary_masks"}


# Local checkpoint loading

def patch_rope_config(config):
    """Normalize legacy RoPE metadata using the original inference defaults."""
    text_config = config.text_config
    scaling = getattr(text_config, "rope_scaling", None)
    if scaling is None:
        scaling = dict(getattr(text_config, "rope_parameters", None) or {})
    else:
        scaling = dict(scaling)
    scaling.setdefault("rope_type", "default")
    scaling.setdefault("mrope_section", [24, 20, 20])
    if "rope_theta" in scaling:
        text_config.rope_theta = scaling.pop("rope_theta")
    text_config.rope_scaling = scaling
    return config


def load_model(
    model_dir, device="cuda:0", dtype="auto", attention="sdpa", max_pixels=None
):
    model_dir = Path(model_dir).resolve()
    if not (model_dir / "model.safetensors.index.json").is_file():
        raise FileNotFoundError(
            f"Missing checkpoint index in {model_dir}. See tracer-4b/README.md."
        )
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Install a CUDA-enabled PyTorch build or use --device cpu."
        )
    if attention == "flash_attention_2" and device.type != "cuda":
        raise ValueError("flash_attention_2 requires a CUDA device.")
    if dtype == "auto" and device.type == "cpu":
        dtype = "float32"
    torch_dtype = "auto" if dtype == "auto" else getattr(torch, dtype)
    config = patch_rope_config(
        LogicalExpertConfig.from_pretrained(model_dir, local_files_only=True)
    )
    model, info = TRACER.from_pretrained(
        model_dir,
        config=config,
        dtype=torch_dtype,
        attn_implementation=attention,
        local_files_only=True,
        device_map=None,
        output_loading_info=True,
    )
    problems = {
        key: info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if info.get(key)
    }
    if problems:
        raise RuntimeError(
            f"Checkpoint does not match the TRACER architecture: {problems}"
        )
    model = model.to(device).eval()
    # Preserve checkpoint parameter flags. Changing them can select different
    # BF16 operator paths; the pipeline disables autograd with torch.no_grad().
    processor_kwargs = {"max_pixels": max_pixels} if max_pixels is not None else {}
    processor = AutoProcessor.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=False,
        extra_special_tokens={},
        **processor_kwargs,
    )
    return model, processor


# Greedy text decoding

def normalize_token_ids(value) -> List[int]:
    if value is None:
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [int(v) for v in value]
    return [int(value)]


def resolve_eos_token_ids(model, processor) -> List[int]:
    eos_ids = normalize_token_ids(
        getattr(model.generation_config, "eos_token_id", None)
    )
    if not eos_ids:
        eos_ids = normalize_token_ids(
            getattr(processor.tokenizer, "eos_token_id", None)
        )
    return eos_ids


def resolve_pad_token_id(model, processor, eos_ids: Iterable[int]) -> int:
    pad_token_id = getattr(model.generation_config, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(processor.tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        eos_ids = list(eos_ids)
        pad_token_id = eos_ids[0] if eos_ids else 0
    return int(pad_token_id)


def greedy_decode_from_prefill(
    model,
    processor,
    prefill_outputs,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
) -> torch.Tensor:
    if prefill_outputs.past_key_values is None:
        raise ValueError(
            "prefill_outputs.past_key_values is None, cannot continue custom decode."
        )
    eos_token_ids = resolve_eos_token_ids(model, processor)
    pad_token_id = resolve_pad_token_id(model, processor, eos_token_ids)
    generated_ids = input_ids.clone()
    running_attention_mask = attention_mask.clone()
    past_key_values = prefill_outputs.past_key_values
    next_token_logits = prefill_outputs.logits[:, -1, :]
    batch_size = input_ids.shape[0]
    finished = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)
    for _ in range(max_new_tokens):
        next_tokens = torch.argmax(next_token_logits, dim=-1)
        if eos_token_ids:
            eos_mask = torch.zeros_like(finished)
            for eos_id in eos_token_ids:
                eos_mask |= next_tokens.eq(eos_id)
        else:
            eos_mask = torch.zeros_like(finished)
        next_tokens = torch.where(
            finished, torch.full_like(next_tokens, pad_token_id), next_tokens
        )
        generated_ids = torch.cat([generated_ids, next_tokens.unsqueeze(-1)], dim=-1)
        running_attention_mask = torch.cat(
            [
                running_attention_mask,
                torch.ones(
                    (batch_size, 1),
                    dtype=running_attention_mask.dtype,
                    device=running_attention_mask.device,
                ),
            ],
            dim=-1,
        )
        finished |= eos_mask
        if finished.all():
            break
        step_input_ids = next_tokens.unsqueeze(-1)
        step_cache_position = torch.tensor(
            [generated_ids.shape[1] - 1], device=generated_ids.device, dtype=torch.long
        )
        model_inputs = model.prepare_inputs_for_generation(
            input_ids=step_input_ids,
            past_key_values=past_key_values,
            attention_mask=running_attention_mask,
            cache_position=step_cache_position,
            use_cache=True,
        )
        step_outputs = model(**model_inputs, return_dict=True)
        past_key_values = step_outputs.past_key_values
        next_token_logits = step_outputs.logits[:, -1, :]
    return generated_ids


# Image inputs and joint text/mask prediction

DEFAULT_PROMPT = (
    "Is this picture real/forgery? First output `Diagnosis: real`, "
    "or `Diagnosis: forgery`, then provide an analysis."
)


def prepare_inputs(processor, image, device, prompt=DEFAULT_PROMPT):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    if inputs.get("attention_mask") is None:
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    inputs["original_images"] = [image]
    return inputs


@torch.no_grad()
def predict(model, processor, image, prompt=DEFAULT_PROMPT, max_new_tokens=2048):
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    image = image.convert("RGB")
    inputs = prepare_inputs(processor, image, model.device, prompt)
    model._cached_sam_cross_hidden_states = None
    try:
        prefill = model(**inputs, use_cache=True, return_dict=True)
        if prefill.seg_logits is None:
            raise RuntimeError("TRACER returned no segmentation logits.")
        # Preserve the original resolution and conversion (floor, not rounding).
        foreground = (
            torch.softmax(prefill.seg_logits, dim=1)[0, 1].float().cpu().numpy()
        )
        probability_mask = Image.fromarray((foreground * 255).astype("uint8"))
        generated = greedy_decode_from_prefill(
            model,
            processor,
            prefill,
            inputs.input_ids,
            inputs.attention_mask,
            max_new_tokens,
        )
        new_ids = generated[:, inputs.input_ids.shape[1] :].cpu().tolist()
        response = processor.batch_decode(
            new_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return response, probability_mask
    finally:
        model._cached_sam_cross_hidden_states = None


# Command-line interface


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def mask_relative_path(path, base):
    relative = path.relative_to(base)
    return relative.with_name(relative.stem + "_mask.png")


def resume_token(path, run_signature):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashlib.sha256(f"{run_signature}:{path}:{digest}".encode()).hexdigest()


def mask_matches_run(path, token):
    try:
        with Image.open(path) as mask:
            mask.load()
            return mask.info.get("tracer_resume") == token
    except (OSError, ValueError):
        return False


def print_output_summary(output_dir, succeeded, failed, binary_mask=False):
    print(f"Completed: {succeeded} succeeded, {failed} failed.")
    print(f"Masks: {output_dir / 'masks'}")
    print(f"Responses: {output_dir / 'response.json'}")
    if binary_mask:
        print(f"Binary masks: {output_dir / 'binary_masks'}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "example",
        help="Image file or directory (default: example/ in the repository)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=ROOT / "tracer-4b",
        help="Checkpoint directory (default: tracer-4b/ in the repository)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "result",
        help="Output directory (default: result/ in the repository; reused if present)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto"
    )
    parser.add_argument(
        "--attn-implementation",
        choices=["sdpa", "flash_attention_2", "eager"],
        default="sdpa",
    )
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument(
        "--max-pixels",
        type=int,
        help="Override the checkpoint image processor pixel limit",
    )
    parser.add_argument(
        "--prompt", help="Override the original binary diagnosis prompt"
    )
    parser.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include images in subdirectories, excluding mask folders (enabled by default)",
    )
    parser.add_argument("--limit", type=int, help="Process only the first N images")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse matching responses and masks; recompute changed or missing results",
    )
    parser.add_argument(
        "--binary-mask",
        action="store_true",
        help="Also save thresholded binary masks under binary_masks/",
    )
    args = parser.parse_args()
    for name in ("max_new_tokens", "max_pixels", "limit"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    return args


def main():
    args = parse_args()
    input_path, output_dir, model_dir = (
        args.input.resolve(),
        args.output_dir.resolve(),
        args.model_dir.resolve(),
    )
    if input_path.is_file() and input_path.suffix.lower() in EXTENSIONS:
        images, base = [input_path], input_path.parent
    elif input_path.is_dir():
        base = input_path
        candidates = input_path.rglob("*") if args.recursive else input_path.iterdir()
        images = sorted(
            p
            for p in candidates
            if p.is_file()
            and p.suffix.lower() in EXTENSIONS
            and output_dir not in p.resolve().parents
            and not MASK_DIRECTORIES.intersection(p.relative_to(base).parts[:-1])
        )
    else:
        raise ValueError(f"Not a supported image or directory: {input_path}")
    if args.limit:
        images = images[: args.limit]
    if not images:
        raise ValueError(f"No supported images found in {input_path}")
    mask_sources = {}
    for path in images:
        relative_mask = mask_relative_path(path, base)
        if relative_mask in mask_sources:
            raise ValueError(
                f"Input names produce the same mask {relative_mask}: "
                f"{mask_sources[relative_mask]} and {path}. Rename one input image."
            )
        mask_sources[relative_mask] = path
    if (
        output_dir == input_path
        or output_dir == model_dir
        or model_dir in output_dir.parents
    ):
        raise ValueError(
            "Use a separate output directory outside the checkpoint directory."
        )

    prompt = args.prompt or DEFAULT_PROMPT
    source_hash = hashlib.sha256()
    for path in sorted(
        [
            ROOT / "inference.py",
            *(ROOT / "model").rglob("*.py"),
        ]
    ):
        source_hash.update(path.relative_to(ROOT).as_posix().encode())
        source_hash.update(path.read_bytes())
    checkpoint_files = sorted(p for p in model_dir.iterdir() if p.is_file())
    settings = {
        "input": str(input_path),
        "model_dir": str(model_dir),
        "prompt": prompt,
        "max_new_tokens": args.max_new_tokens,
        "max_pixels": args.max_pixels,
        "dtype": args.dtype,
        "device": args.device,
        "attention": args.attn_implementation,
        "binary_mask": args.binary_mask,
        "mask_format": "probability_png_uint8",
        "source_sha256": source_hash.hexdigest(),
        "checkpoint_files": [
            [p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in checkpoint_files
        ],
    }
    run_signature = hashlib.sha256(
        json.dumps(settings, sort_keys=True).encode("utf-8")
    ).hexdigest()
    result_file = output_dir / "response.json"
    results = []
    done = set()
    if args.resume and result_file.is_file():
        saved = json.loads(result_file.read_text(encoding="utf-8"))
        if not isinstance(saved, list):
            raise ValueError("response.json must contain a list of image responses.")
        current_images = {str(path): path for path in images}
        for row in saved:
            name = row.get("image", row.get("image_path")) if isinstance(row, dict) else None
            if not isinstance(name, str) or not isinstance(row.get("response"), str):
                raise ValueError("Each response must contain an image and response string.")
            path = Path(name)
            path = (base / path).resolve() if not path.is_absolute() else path.resolve()
            if str(path) not in current_images or str(path) in done:
                continue
            relative_mask = mask_relative_path(path, base)
            token = resume_token(path, run_signature)
            if not mask_matches_run(output_dir / "masks" / relative_mask, token):
                continue
            if args.binary_mask and not mask_matches_run(
                output_dir / "binary_masks" / relative_mask, token
            ):
                continue
            results.append({"image": str(path), "response": row["response"]})
            done.add(str(path))
    remaining = [p for p in images if str(p) not in done]
    succeeded = len(images) - len(remaining)
    if not remaining:
        atomic_json(result_file, results)
        print_output_summary(output_dir, succeeded, 0, args.binary_mask)
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading TRACER from {model_dir}", flush=True)
    model, processor = load_model(
        model_dir, args.device, args.dtype, args.attn_implementation, args.max_pixels
    )
    atomic_json(result_file, results)
    (output_dir / "masks").mkdir(exist_ok=True)
    if args.binary_mask:
        (output_dir / "binary_masks").mkdir(exist_ok=True)
    failed = 0
    with tqdm(
        total=len(images),
        initial=succeeded,
        desc="Processing Images",
        unit="image",
        dynamic_ncols=True,
    ) as progress:
        for path in remaining:
            try:
                with Image.open(path) as raw:
                    image = raw.convert("RGB")
                response, mask = predict(
                    model, processor, image, prompt, args.max_new_tokens
                )
                mask = mask.convert("L")
                relative_mask = mask_relative_path(path, base)
                mask_path = output_dir / "masks" / relative_mask
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                # Keep resume validation inside the PNG; the answer JSON stays minimal.
                metadata = PngInfo()
                metadata.add_text("tracer_resume", resume_token(path, run_signature))
                mask.save(mask_path, pnginfo=metadata)
                entry = {"image": str(path), "response": response}
                if args.binary_mask:
                    binary_path = output_dir / "binary_masks" / relative_mask
                    binary_path.parent.mkdir(parents=True, exist_ok=True)
                    mask.point(lambda value: 255 if value >= 128 else 0).save(
                        binary_path, pnginfo=metadata
                    )
                results = [r for r in results if r["image"] != str(path)] + [entry]
                atomic_json(result_file, results)
                succeeded += 1
            except Exception as exc:
                failed += 1
                reason = str(exc).split("\n", 1)[0][:200]
                tqdm.write(
                    f"Failed: {path.name} ({type(exc).__name__}: {reason})",
                    file=sys.stderr,
                )
            finally:
                progress.set_postfix(failed=failed, refresh=False)
                progress.update(1)
    print_output_summary(output_dir, succeeded, failed, args.binary_mask)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(str(exc))
