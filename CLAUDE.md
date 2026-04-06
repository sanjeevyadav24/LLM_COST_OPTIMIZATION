# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A single-file Python CLI tool (`app.py`) that extracts text from images using Claude's vision API. Given a source image and a reference/annotated image marking regions of interest, it returns structured JSON with the extracted fields.

## Setup

Install the Anthropic SDK and set your API key:

```bash
pip install anthropic
export ANTHROPIC_API_KEY=your_key_here
```

## Running the Tool

```bash
python app.py --image1 path/to/source.png --image2 path/to/reference.png
python app.py --image1 invoice.jpg --image2 invoice_annotated.jpg --output result.json
python app.py --image1 source.png --image2 ref.png --model claude-sonnet-4-6 --instructions "focus on dates"
```

CLI arguments: `--image1` (source image, required), `--image2` (annotated reference, required), `--output` (JSON output path, optional), `--instructions` (extra prompt instructions), `--model` (default: `claude-opus-4-5`).

## Architecture

All logic lives in `app.py` with four functions:

- `load_image_as_base64(path)` — reads an image file, detects media type (JPEG/PNG/GIF/WEBP), returns base64-encoded data URI
- `build_prompt(instructions)` — constructs the system prompt and output JSON schema
- `extract_text(image1, image2, instructions, model)` — core function: encodes both images, calls `client.messages.create()` with a multi-image message, strips markdown fences from the response, returns parsed JSON with a `_meta` block containing model name and token counts
- `main()` — argparse CLI entry point

## Output Schema

```json
{
  "fields": [
    { "field_name": "snake_case_label", "extracted_text": "...", "confidence": "high|medium|low", "notes": "..." }
  ],
  "extraction_summary": "one-sentence description",
  "_meta": { "model": "...", "source_image": "...", "reference_image": "...", "input_tokens": 0, "output_tokens": 0 }
}
```

## Key Notes

- The default model (`claude-opus-4-5`) is expensive; prefer `claude-sonnet-4-6` for development/testing to reduce costs.
- Token usage is tracked in `_meta` for cost monitoring.
- JSON parsing is defensively handled — markdown fences are stripped and malformed responses return an error envelope rather than raising.
