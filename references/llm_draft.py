#!/usr/bin/env python3
"""
Hybrid Excalidraw draft generator.

Delegates JSON element generation to a local LLM (phi4 by default),
then wraps the result in a valid .excalidraw file.

Usage:
    python llm_draft.py <spec.txt> <output.excalidraw> [--model phi4:latest] [--endpoint http://...]
    python llm_draft.py <spec.txt> <output.excalidraw> --local   # use local RTX 4090 instead
"""
import json
import sys
import argparse
import urllib.request
import re
from pathlib import Path

REFERENCES = Path(__file__).parent
TEMPLATES_PATH = REFERENCES / "element-templates.md"
PALETTE_PATH = REFERENCES / "color-palette.md"
SCHEMA_PATH = REFERENCES / "json-schema.md"

PROMPT_TEMPLATE = """\
You are an Excalidraw JSON generator. Your only job is to output a valid JSON array of elements.

## Output rules
- Output ONLY a raw JSON array — no markdown fences, no explanation, no commentary
- The array must be parseable with json.loads()
- Every element needs ALL required fields from the schema

## Excalidraw schema
{schema}

## Color palette (use ONLY these colors — no others)
{palette}

## Element templates (copy-paste and fill in)
{templates}

## Additional rules
- roughness: 0 and opacity: 100 on every element
- fontFamily: 3 on every text element
- Text that lives inside a shape: set containerId to the shape's id
- Shapes that contain text: include the text element id in boundElements
- Arrows: startBinding and endBinding must reference real element ids that exist in your array
- Use descriptive string ids (e.g. "claude_ellipse", "arrow_kimi_local")
- Seed values: use any positive integer; make each seed unique
- versionNonce: use any positive integer; make each one unique

## Diagram spec
{spec}

Output the JSON array now:"""


def load(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def call_ollama(prompt: str, model: str, endpoint: str) -> str:
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "30m",
        "options": {"num_ctx": 16384, "num_gpu": -1},
    }).encode()
    req = urllib.request.Request(
        f"{endpoint}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["response"]


def extract_elements(text: str) -> list:
    # Strip markdown code fences if present
    text = re.sub(r"```(?:json)?\s*\n?", "", text).strip()
    text = text.rstrip("`").strip()

    start = text.find("[")
    end = text.rfind("]") + 1
    if start == -1 or end == 0:
        raise ValueError("No JSON array found in LLM response")

    elements = json.loads(text[start:end])
    if not isinstance(elements, list):
        raise ValueError("Parsed JSON is not a list")
    return elements


def wrap_excalidraw(elements: list) -> dict:
    return {
        "type": "excalidraw",
        "version": 2,
        "source": "https://excalidraw.com",
        "elements": elements,
        "appState": {
            "viewBackgroundColor": "#ffffff",
            "gridSize": 20,
        },
        "files": {},
    }


def main():
    parser = argparse.ArgumentParser(description="Generate Excalidraw draft via local LLM")
    parser.add_argument("spec", help="Path to diagram spec text file")
    parser.add_argument("output", help="Output .excalidraw file path")
    parser.add_argument("--model", default="phi4:latest", help="Ollama model (default: phi4:latest)")
    parser.add_argument(
        "--endpoint",
        default="http://192.168.0.229:11434",
        help="Ollama API endpoint (default: remote RTX 3090)",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use local RTX 4090 instead (http://localhost:11434, model qwen3.8:latest)",
    )
    args = parser.parse_args()

    if args.local:
        args.endpoint = "http://localhost:11434"
        if args.model == "phi4:latest":  # still at default → swap to local winner
            args.model = "qwen3.8:latest"

    schema = load(SCHEMA_PATH)
    palette = load(PALETTE_PATH)
    templates = load(TEMPLATES_PATH)
    spec = load(Path(args.spec))

    prompt = PROMPT_TEMPLATE.format(
        schema=schema,
        palette=palette,
        templates=templates,
        spec=spec,
    )

    print(f"[llm_draft] Model : {args.model}")
    print(f"[llm_draft] Endpoint: {args.endpoint}")
    print(f"[llm_draft] Spec   : {args.spec}  ({len(spec)} chars)")
    print("[llm_draft] Calling model...", flush=True)

    response = call_ollama(prompt, model=args.model, endpoint=args.endpoint)

    print(f"[llm_draft] Got response ({len(response)} chars). Extracting JSON...", flush=True)
    elements = extract_elements(response)
    print(f"[llm_draft] {len(elements)} elements parsed.", flush=True)

    diagram = wrap_excalidraw(elements)
    out_path = Path(args.output)
    out_path.write_text(json.dumps(diagram, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[llm_draft] Saved → {out_path}")


if __name__ == "__main__":
    main()
