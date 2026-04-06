"""
Extract text from image_1 based on reference selections in image_2 using Gemini LLM.
Outputs structured JSON with extracted fields.

Usage:
    python app.py --image1 path/to/source.png --image2 path/to/reference.png
    python app.py --image1 invoice.jpg --image2 invoice_annotated.jpg --output result.json

Requires:
    GOOGLE_API_KEY environment variable
    config.yaml in the same directory (generation parameters)
"""

import base64
import json
import argparse
import os
import sys
from pathlib import Path

import yaml
from google import genai
from google.genai import types


# ── config ────────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    """Load config.yaml from disk."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(path) as f:
        return yaml.safe_load(f)


def load_template(template_path: str = "template.json") -> dict:
    """Load template.json containing countrycode and instructions."""
    path = Path(template_path)
    if not path.exists():
        raise FileNotFoundError(f"Template file not found: {template_path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── helpers ──────────────────────────────────────────────────────────────────

def load_image_as_base64(image_path: str) -> tuple[str, str]:
    """
    Load an image from disk and return (base64_data, media_type).
    Supports: JPEG, PNG, GIF, WEBP.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    suffix = path.suffix.lower()
    media_type_map = {
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png":  "image/png",
        ".gif":  "image/gif",
        ".webp": "image/webp",
    }
    media_type = media_type_map.get(suffix)
    if not media_type:
        raise ValueError(f"Unsupported image type '{suffix}'. Use JPG, PNG, GIF, or WEBP.")

    with open(path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")

    return data, media_type


def build_prompt(
    extra_instructions: str = "",
    countrycode: str = "",
    prompt_file: str = "core_prompt.txt",
) -> str:
    """Return the prompt loaded from core_prompt.txt, with template context appended."""
    path = Path(prompt_file)
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
    base = path.read_text(encoding="utf-8").rstrip()
    if countrycode:
        base += f"\n\nCountry context: {countrycode}. Apply locale-appropriate formatting for dates, currency, and numbers."
    if extra_instructions:
        base += f"\n\nAdditional instructions: {extra_instructions}"
    return base


# ── core extraction ───────────────────────────────────────────────────────────

def extract_text(
    image1_path: str,
    image2_path: str,
    extra_instructions: str = "",
    config: dict | None = None,
) -> dict:
    """
    Call Gemini with both images and return the parsed JSON result.

    Parameters
    ----------
    image1_path         : path to the SOURCE image
    image2_path         : path to the REFERENCE / annotated image
    extra_instructions  : optional free-text additions to the prompt
    config              : parsed config dict (loaded from config.yaml)
    """
    if config is None:
        config = {}

    model = config.get("model", "gemini-3-flash-preview")
    gen_cfg = config.get("generation", {})
    thinking_cfg = config.get("thinking", {})

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("No API key found. Set the GOOGLE_API_KEY environment variable.")
    client = genai.Client(api_key=api_key)

    template = load_template()
    countrycode = template.get("countrycode", "")
    template_instructions = template.get("instructions", "")
    combined_instructions = "\n".join(filter(None, [template_instructions, extra_instructions]))

    img1_data, img1_type = load_image_as_base64(image1_path)
    img2_data, img2_type = load_image_as_base64(image2_path)

    prompt = build_prompt(combined_instructions, countrycode)

    contents = [
        types.Part(text="IMAGE 1 (SOURCE — extract text FROM this image):"),
        types.Part(inline_data=types.Blob(mime_type=img1_type, data=base64.b64decode(img1_data))),
        types.Part(text="IMAGE 2 (REFERENCE — shows which regions to extract):"),
        types.Part(inline_data=types.Blob(mime_type=img2_type, data=base64.b64decode(img2_data))),
        types.Part(text=prompt),
    ]

    # build GenerateContentConfig from config.yaml values
    generate_config_kwargs = {}
    if "temperature" in gen_cfg:
        generate_config_kwargs["temperature"] = gen_cfg["temperature"]
    if "top_p" in gen_cfg:
        generate_config_kwargs["top_p"] = gen_cfg["top_p"]
    if "top_k" in gen_cfg:
        generate_config_kwargs["top_k"] = gen_cfg["top_k"]
    if "max_output_tokens" in gen_cfg:
        generate_config_kwargs["max_output_tokens"] = gen_cfg["max_output_tokens"]
    if "candidate_count" in gen_cfg:
        generate_config_kwargs["candidate_count"] = gen_cfg["candidate_count"]

    if thinking_cfg.get("enabled"):
        generate_config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_budget=thinking_cfg.get("budget_tokens", 1024)
        )

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(**generate_config_kwargs) if generate_config_kwargs else None,
    )

    raw_text = response.text.strip()

    # strip accidental markdown fences
    if raw_text.startswith("```"):
        lines = raw_text.splitlines()
        raw_text = "\n".join(
            line for line in lines if not line.strip().startswith("```")
        ).strip()

    try:
        result = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        result = {
            "error": "Failed to parse JSON from LLM response",
            "raw_response": raw_text,
            "parse_error": str(exc),
        }

    # attach metadata
    usage = response.usage_metadata
    result["_meta"] = {
        "model": model,
        "source_image": image1_path,
        "reference_image": image2_path,
        "input_tokens": usage.prompt_token_count if usage else None,
        "output_tokens": usage.candidates_token_count if usage else None,
    }

    return result


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract text from image_1 based on annotated regions in image_2."
    )
    parser.add_argument("--image1", required=True, help="Path to the SOURCE image.")
    parser.add_argument(
        "--image2", required=True, help="Path to the REFERENCE (annotated) image."
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save the JSON output (e.g. result.json). "
             "If omitted, prints to stdout.",
    )
    parser.add_argument(
        "--instructions",
        default="",
        help="Optional extra instructions passed to the LLM.",
    )
    parser.add_argument(
        "--model",
        default="gemini-3-flash-preview",
        help="Gemini model to use (default: gemini-3-flash-preview).",
    )
    args = parser.parse_args()

    print(f"[*] Extracting from '{args.image1}' using reference '{args.image2}' …")

    try:
        config = load_config()
        if args.model:
            config["model"] = args.model
        result = extract_text(
            image1_path=args.image1,
            image2_path=args.image2,
            extra_instructions=args.instructions,
            config=config,
        )
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    json_output = json.dumps(result, indent=2, ensure_ascii=False)

    if args.output:
        Path(args.output).write_text(json_output, encoding="utf-8")
        print(f"[✓] JSON saved to '{args.output}'")
        if "fields" in result:
            print(f"[✓] Extracted {len(result['fields'])} field(s):")
            for field in result["fields"]:
                print(f"    • {field['field_name']}: {field['extracted_text']!r}  [{field['confidence']}]")
    else:
        print(json_output)


# ── programmatic usage example ────────────────────────────────────────────────

def example_usage():
    """
    Example of using extract_text() directly in your own code.

    result = extract_text(
        image1_path="invoice.jpg",
        image2_path="invoice_annotated.jpg",
        extra_instructions="Focus on monetary values; format amounts with currency symbol.",
    )

    for field in result.get("fields", []):
        print(field["field_name"], "->", field["extracted_text"])
    """
    pass


if __name__ == "__main__":
    main()
