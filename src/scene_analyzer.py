"""
ADAS prompt framework and VLM inference.

The prompts, generation settings and format checks follow Chapter 8 of the
thesis (Section 8.3): a shared system preamble, four prompt modes, greedy
decoding, a format check for each mode, and one retry at temperature 0.1
when the check fails.
"""
import re
import time

SYSTEM_PREAMBLE = (
    "You are an expert ADAS perception system analysing a driving scene from a forward-facing "
    "vehicle camera. You receive an image that may include a LiDAR depth overlay, where points are "
    "coloured by metric distance: blue points indicate near-field at 0-10 m (critical proximity), "
    "green points indicate mid-range at 10-25 m (caution zone), and red points indicate far-field "
    "at 25-50 m (awareness only). Respond only in the requested structured format below. "
    "Prioritise safety-critical information. All distances are approximate estimates based on "
    "visual and depth cues."
)

PROMPTS = {
    "full_analysis": (
        "TASK: Provide a complete ADAS scene analysis in the following format.\n"
        "1. SCENE CONTEXT: road type, weather, lighting, lane configuration.\n"
        "2. OBJECT DETECTION: list every visible road user as a numbered item with type "
        "(vehicle / pedestrian / cyclist / motorcyclist / other), position (left / centre / right "
        "of frame), range (near / mid / far), estimated distance in metres, and motion state "
        "(stationary / moving / crossing).\n"
        "3. HAZARD ASSESSMENT: ranked highest severity first. For each: severity "
        "(CRITICAL / HIGH / MEDIUM / LOW), hazard type, and location.\n"
        "4. DRIVING RECOMMENDATION: single concrete action, one sentence."
    ),
    "hazard_only": (
        "TASK: Identify the SINGLE most critical hazard in this driving scene.\n"
        "HAZARD: <type>\n"
        "LOCATION: <left / centre / right, near / mid / far>\n"
        "SEVERITY: CRITICAL / HIGH / MEDIUM / LOW\n"
        "ACTION: <single immediate action>\n"
        "If no hazard is visible, respond exactly:\n"
        "HAZARD: NONE\n"
        "ACTION: PROCEED"
    ),
    "depth_aware": (
        "TASK: Analyse this driving scene using BOTH the camera image AND the LiDAR depth overlay. "
        "Use the depth-colour cues:\n"
        "- BLUE objects (0-10 m): TREAT AS CRITICAL - immediate threat\n"
        "- GREEN objects (10-25 m): TREAT AS CAUTIONARY - monitor\n"
        "- RED objects (25-50 m): TREAT AS AWARENESS - note presence\n"
        "Provide:\n"
        "1. PROXIMITY-RANKED HAZARDS: list strictly in order of distance (nearest first). For each: "
        "type, depth-colour band, estimated distance, severity.\n"
        "2. PRIMARY THREAT: identify the single closest object requiring driver attention.\n"
        "3. SAFE-DISTANCE ASSESSMENT: state whether ego-vehicle has safe stopping distance to the "
        "primary threat (YES / NO / UNCERTAIN) with brief reason.\n"
        "Use depth-colour cues to override apparent visual size when ranking proximity."
    ),
    "object_count": (
        "TASK: Provide an exhaustive enumeration of every road user visible in this scene. "
        "Format as a numbered list.\n"
        "For each: TYPE (vehicle / pedestrian / cyclist / motorcyclist / other) | POSITION "
        "(left / centre / right, lane number if applicable) | DISTANCE (near 0-10 m / mid 10-25 m / "
        "far 25-50 m) | MOTION (stationary / moving slowly / moving fast / crossing / approaching / "
        "receding).\n"
        "Then provide TOTALS:\n"
        "- Vehicles: <count>\n"
        "- Pedestrians: <count>\n"
        "- Cyclists / motorcyclists: <count>\n"
        "- TOTAL ROAD USERS: <count>\n"
        "SCENE DENSITY: LOW (<=3) / MEDIUM (4-8) / HIGH (>8)"
    ),
}

# Output length per mode (thesis Section 8.3, implementation considerations)
MAX_NEW_TOKENS = {
    "hazard_only": 256,
    "full_analysis": 512,
    "depth_aware": 512,
    "object_count": 768,
}

RETRY_TEMPERATURE = 0.1
RETRY_SEED = 0

_SEVERITY = r"(CRITICAL|HIGH|MEDIUM|LOW)"


def build_prompt(prompt_type):
    """Full text prompt for a mode: the shared preamble followed by the mode's task."""
    if prompt_type not in PROMPTS:
        raise ValueError(f"Unknown prompt type: {prompt_type}. Use one of {sorted(PROMPTS)}")
    return SYSTEM_PREAMBLE + "\n\n" + PROMPTS[prompt_type]


def _normalise(text):
    """Upper-case copy without markdown emphasis, so the checks ignore bold or heading marks."""
    return re.sub(r"[*#_`]", "", text).upper()


def _in_order(text, headers):
    """Missing headers, or headers that appear out of order, given in their expected order."""
    missing, pos = [], -1
    for h in headers:
        m = re.search(re.escape(h), text[pos + 1:])
        if m is None:
            missing.append(h)
        else:
            pos = pos + 1 + m.start()
    return missing


def check_format(text, prompt_type):
    """
    Check an answer against the structure that its prompt mode asks for.

    Returns (ok, missing), where missing lists the parts that were not found.
    This is the check behind Structured Output Compliance (SOC).
    """
    t = _normalise(text or "")
    missing = []
    if prompt_type == "full_analysis":
        missing = _in_order(t, ["SCENE CONTEXT", "OBJECT DETECTION", "HAZARD ASSESSMENT",
                                "DRIVING RECOMMENDATION"])
        if "HAZARD ASSESSMENT" not in missing:
            section = t.split("HAZARD ASSESSMENT", 1)[1].split("DRIVING RECOMMENDATION", 1)[0]
            if not re.search(_SEVERITY + r"|\bNONE\b|\bNO HAZARD", section):
                missing.append("severity level")
    elif prompt_type == "hazard_only":
        if re.search(r"^\s*HAZARD:\s*NONE\b", t, re.M) and re.search(r"^\s*ACTION:\s*PROCEED\b", t, re.M):
            return True, []
        for field, pattern in [("HAZARD", r"^\s*HAZARD:\s*\S"), ("LOCATION", r"^\s*LOCATION:\s*\S"),
                               ("SEVERITY", r"^\s*SEVERITY:\s*" + _SEVERITY), ("ACTION", r"^\s*ACTION:\s*\S")]:
            if not re.search(pattern, t, re.M):
                missing.append(field)
    elif prompt_type == "depth_aware":
        missing = _in_order(t, ["PROXIMITY-RANKED HAZARDS", "PRIMARY THREAT", "SAFE-DISTANCE ASSESSMENT"])
        if "SAFE-DISTANCE ASSESSMENT" not in missing:
            section = t.split("SAFE-DISTANCE ASSESSMENT", 1)[1]
            if not re.search(r"\b(YES|NO|UNCERTAIN)\b", section):
                missing.append("YES / NO / UNCERTAIN")
    elif prompt_type == "object_count":
        if not re.search(r"^\s*\d+[.)]\s*\S", t, re.M):
            missing.append("numbered list")
        for field, pattern in [("Vehicles", r"VEHICLES:\s*\d+"), ("Pedestrians", r"PEDESTRIANS:\s*\d+"),
                               ("Cyclists / motorcyclists", r"CYCLISTS\s*/\s*MOTORCYCLISTS:\s*\d+"),
                               ("TOTAL ROAD USERS", r"TOTAL ROAD USERS:\s*\d+"),
                               ("SCENE DENSITY", r"SCENE DENSITY:\s*(LOW|MEDIUM|HIGH)")]:
            if not re.search(pattern, t):
                missing.append(field)
    else:
        raise ValueError(f"Unknown prompt type: {prompt_type}")
    return len(missing) == 0, missing


def _model_inputs(image, prompt, model, processor):
    model_name = model.config._name_or_path.lower()
    if "paligemma" in model_name:
        return processor(text=prompt, images=image, return_tensors="pt").to(model.device)
    conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(conversation, add_generation_prompt=True)
    return processor(images=image, text=text, return_tensors="pt").to(model.device)


def _generate(inputs, model, processor, max_tokens, sample):
    import torch

    kwargs = dict(max_new_tokens=max_tokens)
    if sample:
        torch.manual_seed(RETRY_SEED)
        kwargs.update(do_sample=True, temperature=RETRY_TEMPERATURE)
    else:
        kwargs.update(do_sample=False)
    with torch.no_grad():
        output = model.generate(**inputs, **kwargs)
    # Decode only the newly generated tokens, so the prompt never leaks into the answer
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()


def analyze_scene(image, model, processor, prompt_type="full_analysis", max_tokens=None,
                  return_details=False, retry=True):
    """
    Run the VLM on one driving scene with one prompt mode.

    Decoding is greedy (do_sample=False). If the answer fails the format check of its mode,
    one retry is made with sampling at temperature 0.1 (fixed seed). The answer that passes is
    kept; if neither passes, the first (greedy) answer is kept.

    Args:
        image: PIL image (plain camera image, or the image with the LiDAR depth overlay)
        model, processor: loaded VLM
        prompt_type: key of PROMPTS
        max_tokens: output length; defaults to MAX_NEW_TOKENS for the mode
        return_details: if True, return a dict with the answer and the check results
        retry: allow the single retry described above

    Returns:
        str, or dict with keys text, valid_first, valid, attempts, missing, seconds, max_new_tokens
    """
    prompt = build_prompt(prompt_type)
    max_tokens = max_tokens or MAX_NEW_TOKENS[prompt_type]
    inputs = _model_inputs(image, prompt, model, processor)

    start = time.time()
    text = _generate(inputs, model, processor, max_tokens, sample=False)
    ok_first, missing = check_format(text, prompt_type)
    ok, attempts = ok_first, 1
    if not ok_first and retry:
        attempts = 2
        text_retry = _generate(inputs, model, processor, max_tokens, sample=True)
        ok_retry, missing_retry = check_format(text_retry, prompt_type)
        if ok_retry:
            text, ok, missing = text_retry, True, missing_retry
    seconds = time.time() - start

    if not return_details:
        return text
    return {"text": text, "valid_first": ok_first, "valid": ok, "attempts": attempts,
            "missing": missing, "seconds": round(seconds, 2), "max_new_tokens": max_tokens}


def batch_analyze(image_paths, model, processor, prompt_type="full_analysis"):
    """
    Analyze several scenes one after the other with the same prompt mode.

    Returns:
        dict: {image path: answer text}
    """
    import torch
    from PIL import Image

    results = {}
    for i, path in enumerate(image_paths):
        print(f"  Analyzing [{i + 1}/{len(image_paths)}]: {path}")
        img = Image.open(path).convert("RGB")
        results[path] = analyze_scene(img, model, processor, prompt_type)
        torch.cuda.empty_cache()
    return results
