"""analyze_scene with a stand-in model: greedy first, one retry when the format check fails."""
import torch

from src.scene_analyzer import analyze_scene

GOOD = "HAZARD: pedestrian\nLOCATION: right, near\nSEVERITY: HIGH\nACTION: brake"
BAD = "There is a pedestrian on the right."


class _Inputs(dict):
    def to(self, device):
        return self


class FakeProcessor:
    def apply_chat_template(self, conversation, add_generation_prompt=True):
        return "[INST] <image> " + conversation[0]["content"][1]["text"] + " [/INST]"

    def __call__(self, images=None, text=None, return_tensors="pt"):
        return _Inputs(input_ids=torch.ones((1, 7), dtype=torch.long))

    def decode(self, tokens, skip_special_tokens=True):
        return {1: GOOD, 2: BAD}[int(tokens[0])]


class FakeModel:
    """Answers BAD when decoding greedily and GOOD when sampling, so the retry is exercised."""
    device = "cpu"

    class config:
        _name_or_path = "llava-hf/llava-v1.6-mistral-7b-hf"

    def __init__(self, greedy_answer=2):
        self.greedy_answer = greedy_answer
        self.calls = []

    def generate(self, input_ids, max_new_tokens, do_sample, temperature=None):
        self.calls.append((do_sample, temperature, max_new_tokens))
        new = 1 if do_sample else self.greedy_answer
        return torch.cat([input_ids, torch.tensor([[new]])], dim=1)


def test_retry_after_failed_format_check():
    model = FakeModel(greedy_answer=2)
    res = analyze_scene(None, model, FakeProcessor(), "hazard_only", return_details=True)
    assert model.calls == [(False, None, 256), (True, 0.1, 256)]
    assert res["text"] == GOOD and res["valid"] and not res["valid_first"] and res["attempts"] == 2


def test_no_retry_when_first_answer_passes():
    model = FakeModel(greedy_answer=1)
    text = analyze_scene(None, model, FakeProcessor(), "hazard_only")
    assert text == GOOD and model.calls == [(False, None, 256)]
