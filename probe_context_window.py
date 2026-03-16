#!/usr/bin/env python3
"""
Probe the practical context window of any OpenAI-compatible chat model.

What it does:
1) Tests common context checkpoints (2K/4K/8K/...).
2) Finds a success/failure bracket.
3) Runs binary search to estimate the limit.
4) Prints a safe prompt budget for session compression strategies.
"""

from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Callable


DEFAULT_CHECKPOINTS = [
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
    524288,
    1048576,
]

CTX_RE = re.compile(r"available context size \((\d+)\s*tokens\)", re.IGNORECASE)
REQ_RE = re.compile(r"request \((\d+)\s*tokens\)", re.IGNORECASE)


@dataclass
class ProbeResult:
    ok: bool
    units: int
    status: int | None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    error_message: str | None = None
    error_code: str | None = None
    available_context: int | None = None
    request_tokens: int | None = None


def normalize_endpoint(base_url: str) -> str:
    value = base_url.strip().rstrip("/")
    if value.endswith("/chat/completions"):
        return value
    if value.endswith("/v1"):
        return value + "/chat/completions"
    return value + "/v1/chat/completions"


def parse_checkpoints(raw: str) -> list[int]:
    items: list[int] = []
    for part in raw.split(","):
        text = part.strip()
        if not text:
            continue
        items.append(int(text))
    if not items:
        raise ValueError("checkpoints cannot be empty")
    return sorted(set(items))


def maybe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_error_context(message: str | None) -> tuple[int | None, int | None]:
    if not message:
        return None, None
    ctx_match = CTX_RE.search(message)
    req_match = REQ_RE.search(message)
    available = int(ctx_match.group(1)) if ctx_match else None
    request_tokens = int(req_match.group(1)) if req_match else None
    return available, request_tokens


def build_prompt(units: int, atom: str) -> str:
    if units <= 0:
        return atom
    return (atom + " ") * units


def send_probe(
    endpoint: str,
    api_key: str | None,
    model: str,
    units: int,
    atom: str,
    completion_field: str,
    max_output_tokens: int,
    timeout: float,
) -> ProbeResult:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": build_prompt(units, atom)}],
        "temperature": 0,
    }
    payload[completion_field] = max_output_tokens

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")

    status: int | None = None
    raw_text = ""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.getcode()
            raw_text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        status = exc.code
        raw_text = exc.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return ProbeResult(
            ok=False,
            units=units,
            status=None,
            error_message=f"network error: {exc}",
        )

    parsed: dict[str, Any] | None = None
    try:
        obj = json.loads(raw_text)
        if isinstance(obj, dict):
            parsed = obj
    except Exception:
        parsed = None

    if status is not None and 200 <= status < 300 and parsed is not None and "error" not in parsed:
        usage = parsed.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        return ProbeResult(
            ok=True,
            units=units,
            status=status,
            prompt_tokens=maybe_int(usage.get("prompt_tokens")),
            completion_tokens=maybe_int(usage.get("completion_tokens")),
            total_tokens=maybe_int(usage.get("total_tokens")),
        )

    message = None
    code = None
    if parsed and isinstance(parsed.get("error"), dict):
        err = parsed["error"]
        message = err.get("message")
        code = err.get("code")
    if message is None:
        message = raw_text.strip()[:300] if raw_text else "unknown error"
    available, req_tokens = parse_error_context(message)
    return ProbeResult(
        ok=False,
        units=units,
        status=status,
        error_message=message,
        error_code=str(code) if code is not None else None,
        available_context=available,
        request_tokens=req_tokens,
    )


def calibrate(
    probe: Callable[[int], ProbeResult],
    sleep_seconds: float,
) -> tuple[float, float]:
    points: list[tuple[int, int]] = []
    for units in (32, 256):
        result = probe(units)
        if not result.ok or result.prompt_tokens is None:
            continue
        points.append((units, result.prompt_tokens))
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    if len(points) >= 2:
        (x1, y1), (x2, y2) = points[0], points[1]
        slope = (y2 - y1) / float(x2 - x1)
        if slope <= 0:
            return 1.0, 0.0
        intercept = y1 - slope * x1
        return slope, intercept

    if len(points) == 1:
        x, y = points[0]
        slope = y / float(max(1, x))
        if slope <= 0:
            slope = 1.0
        return slope, 0.0

    return 1.0, 0.0


def estimate_units_for_total(
    target_total_tokens: int,
    slope: float,
    intercept: float,
    max_output_tokens: int,
) -> int:
    target_prompt = max(1, target_total_tokens - max_output_tokens)
    est = (target_prompt - intercept) / max(slope, 1e-6)
    return max(1, int(math.floor(est)))


def fmt_int(value: int | None) -> str:
    if value is None:
        return "?"
    return f"{value:,}"


def mask_secret(secret: str) -> str:
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"


def prompt_required(label: str, default: str = "", secret: bool = False) -> str:
    while True:
        suffix = ""
        if default:
            shown = mask_secret(default) if secret else default
            suffix = f" [{shown}]"
        prompt_text = f"{label}{suffix}: "

        if secret:
            raw = getpass.getpass(prompt_text)
        else:
            raw = input(prompt_text)

        value = raw.strip()
        if value:
            return value
        if default:
            return default
        print(f"{label} is required.")


def print_probe_line(prefix: str, target: int | None, result: ProbeResult) -> None:
    target_text = fmt_int(target) if target is not None else "-"
    if result.ok:
        print(
            f"{prefix} target={target_text} | units={result.units:,} | OK "
            f"| prompt={fmt_int(result.prompt_tokens)} | total={fmt_int(result.total_tokens)}"
        )
        return
    extra = []
    if result.available_context is not None:
        extra.append(f"ctx={result.available_context:,}")
    if result.request_tokens is not None:
        extra.append(f"req={result.request_tokens:,}")
    extra_text = f" ({', '.join(extra)})" if extra else ""
    print(
        f"{prefix} target={target_text} | units={result.units:,} | FAIL "
        f"| status={result.status if result.status is not None else '?'} "
        f"| err={result.error_message}{extra_text}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Probe context window for an OpenAI-compatible chat model."
    )
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--model", default="")
    parser.add_argument(
        "--no-interactive",
        action="store_true",
        help="Disable startup prompts and rely only on args/env.",
    )
    parser.add_argument("--max-output-tokens", type=int, default=1)
    parser.add_argument("--completion-field", choices=["max_tokens", "max_completion_tokens"], default="max_tokens")
    parser.add_argument("--token-atom", default="x")
    parser.add_argument(
        "--checkpoints",
        default=",".join(str(x) for x in DEFAULT_CHECKPOINTS),
        help="Comma-separated token checkpoints, e.g. 2048,4096,8192",
    )
    parser.add_argument("--max-target", type=int, default=2097152, help="Upper cap for exponential probing.")
    parser.add_argument("--binary-steps", type=int, default=20)
    parser.add_argument("--sleep", type=float, default=0.15)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--safe-margin", type=int, default=256)
    parser.add_argument("--json", action="store_true", help="Print JSON summary at the end.")
    args = parser.parse_args()

    if not args.no_interactive and sys.stdin.isatty():
        print("Interactive setup (press Enter to use default value).")
        args.base_url = prompt_required("Base URL", args.base_url)
        args.api_key = prompt_required("API Key", args.api_key, secret=True)
        args.model = prompt_required("Model", args.model)

    if not args.base_url:
        print("error: missing --base-url or OPENAI_BASE_URL", file=sys.stderr)
        return 2
    if not args.model:
        print("error: missing --model", file=sys.stderr)
        return 2

    endpoint = normalize_endpoint(args.base_url)
    checkpoints = parse_checkpoints(args.checkpoints)
    api_key = args.api_key or None

    def probe(units: int) -> ProbeResult:
        return send_probe(
            endpoint=endpoint,
            api_key=api_key,
            model=args.model,
            units=units,
            atom=args.token_atom,
            completion_field=args.completion_field,
            max_output_tokens=args.max_output_tokens,
            timeout=args.timeout,
        )

    print(f"Endpoint: {endpoint}")
    print(f"Model: {args.model}")
    print("Step 1/3: calibrating units -> prompt tokens ...")
    slope, intercept = calibrate(probe, args.sleep)
    print(f"Calibration: prompt_tokens ~= {slope:.4f} * units + {intercept:.2f}")

    last_ok_result: ProbeResult | None = None
    last_ok_units: int | None = None
    first_fail_result: ProbeResult | None = None
    first_fail_units: int | None = None
    exact_context: int | None = None

    print("Step 2/3: probing common checkpoints ...")
    for size in checkpoints:
        units = estimate_units_for_total(
            target_total_tokens=size,
            slope=slope,
            intercept=intercept,
            max_output_tokens=args.max_output_tokens,
        )
        result = probe(units)
        print_probe_line("[checkpoint]", size, result)

        if result.ok:
            last_ok_result = result
            last_ok_units = units
        else:
            first_fail_result = result
            first_fail_units = units
            if result.available_context is not None:
                exact_context = result.available_context
            break

        if args.sleep > 0:
            time.sleep(args.sleep)

    if last_ok_result is None and first_fail_result is not None:
        print("fatal: failed before any successful probe. Check API key/model/base URL.")
        return 3

    if first_fail_result is None:
        print("No failure in common checkpoints, switching to exponential probing ...")
        target = max(checkpoints) * 2
        if last_ok_units is None:
            last_ok_units = 1
        while target <= args.max_target:
            units = estimate_units_for_total(
                target_total_tokens=target,
                slope=slope,
                intercept=intercept,
                max_output_tokens=args.max_output_tokens,
            )
            if units <= last_ok_units:
                units = last_ok_units + max(1, last_ok_units // 3)
            result = probe(units)
            print_probe_line("[expand]", target, result)
            if result.ok:
                last_ok_result = result
                last_ok_units = units
                target *= 2
            else:
                first_fail_result = result
                first_fail_units = units
                if result.available_context is not None:
                    exact_context = result.available_context
                break
            if args.sleep > 0:
                time.sleep(args.sleep)

    print("Step 3/3: binary refinement ...")
    if (
        last_ok_result is not None
        and first_fail_result is not None
        and last_ok_units is not None
        and first_fail_units is not None
        and first_fail_units - last_ok_units > 1
    ):
        low_units = last_ok_units
        low_result = last_ok_result
        high_units = first_fail_units
        high_result = first_fail_result

        for idx in range(args.binary_steps):
            if high_units - low_units <= 1:
                break
            mid = (low_units + high_units) // 2
            result = probe(mid)
            print_probe_line(f"[binary {idx + 1:02d}]", None, result)
            if result.ok:
                low_units = mid
                low_result = result
            else:
                high_units = mid
                high_result = result
                if result.available_context is not None:
                    exact_context = result.available_context
            if args.sleep > 0:
                time.sleep(args.sleep)

        last_ok_units = low_units
        last_ok_result = low_result
        first_fail_units = high_units
        first_fail_result = high_result
    else:
        print("Binary refinement skipped (already tight bracket or no failure found).")

    lower_bound = last_ok_result.total_tokens if last_ok_result else None
    upper_bound = None
    if first_fail_result is not None:
        if first_fail_result.available_context is not None:
            upper_bound = first_fail_result.available_context
        elif first_fail_result.request_tokens is not None:
            upper_bound = first_fail_result.request_tokens - 1

    estimated_context = exact_context
    if estimated_context is None:
        if upper_bound is not None:
            estimated_context = upper_bound
        else:
            estimated_context = lower_bound

    safe_prompt_budget = None
    if estimated_context is not None:
        safe_prompt_budget = max(1, estimated_context - args.max_output_tokens - args.safe_margin)

    print("\n===== Summary =====")
    print(f"Last success total tokens: {fmt_int(lower_bound)}")
    print(f"First failure parsed upper: {fmt_int(upper_bound)}")
    if exact_context is not None:
        print(f"Detected context window: {exact_context:,} tokens (from provider error message)")
    elif estimated_context is not None:
        print(f"Estimated context window: ~{estimated_context:,} tokens")
    else:
        print("Estimated context window: unknown")
    if safe_prompt_budget is not None:
        print(
            "Recommended prompt budget: "
            f"{safe_prompt_budget:,} tokens "
            f"(max_output={args.max_output_tokens}, safety_margin={args.safe_margin})"
        )

    summary = {
        "model": args.model,
        "endpoint": endpoint,
        "exact_context_tokens": exact_context,
        "estimated_context_tokens": estimated_context,
        "lower_bound_total_tokens": lower_bound,
        "upper_bound_total_tokens": upper_bound,
        "recommended_prompt_budget_tokens": safe_prompt_budget,
        "calibration": {"slope": slope, "intercept": intercept},
        "last_success": asdict(last_ok_result) if last_ok_result else None,
        "first_failure": asdict(first_fail_result) if first_fail_result else None,
        "timestamp": int(time.time()),
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
