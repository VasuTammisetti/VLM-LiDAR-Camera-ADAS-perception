"""Tests for the prompt framework and format checks — no GPU required."""
import pytest

from src.scene_analyzer import MAX_NEW_TOKENS, PROMPTS, SYSTEM_PREAMBLE, build_prompt, check_format

MODES = ["full_analysis", "hazard_only", "depth_aware", "object_count"]


class TestPrompts:
    def test_all_keys_exist(self):
        for key in MODES:
            assert key in PROMPTS, f"Missing prompt: {key}"
            assert key in MAX_NEW_TOKENS

    def test_prompts_not_empty(self):
        for key, prompt in PROMPTS.items():
            assert len(prompt) > 50, f"Prompt '{key}' too short"

    def test_preamble_is_prepended(self):
        for key in MODES:
            assert build_prompt(key).startswith(SYSTEM_PREAMBLE)

    def test_preamble_colour_bands_match_overlay(self):
        assert "blue points indicate near-field at 0-10 m" in SYSTEM_PREAMBLE
        assert "green points indicate mid-range at 10-25 m" in SYSTEM_PREAMBLE
        assert "red points indicate far-field at 25-50 m" in SYSTEM_PREAMBLE

    def test_full_analysis_has_sections(self):
        prompt = PROMPTS["full_analysis"]
        for header in ["SCENE CONTEXT", "OBJECT DETECTION", "HAZARD ASSESSMENT", "DRIVING RECOMMENDATION"]:
            assert header in prompt

    def test_hazard_only_asks_for_single_hazard(self):
        assert "SINGLE most critical hazard" in PROMPTS["hazard_only"]

    def test_max_tokens_per_mode(self):
        assert MAX_NEW_TOKENS == {"hazard_only": 256, "full_analysis": 512, "depth_aware": 512,
                                  "object_count": 768}

    def test_unknown_mode(self):
        with pytest.raises(ValueError):
            build_prompt("nonexistent")


class TestCheckFormat:
    def test_full_analysis_ok(self):
        text = ("1. **Scene Context:** urban road, clear.\n2. Object Detection:\n 1. vehicle, left, near, 8 m\n"
                "3. Hazard Assessment:\n - HIGH: parked car door, left\n4. Driving Recommendation: slow down.")
        assert check_format(text, "full_analysis") == (True, [])

    def test_full_analysis_missing_section(self):
        ok, missing = check_format("Scene Context: x\nObject Detection: y\nHazard Assessment: HIGH", "full_analysis")
        assert not ok and "DRIVING RECOMMENDATION" in missing

    def test_full_analysis_needs_severity(self):
        text = "Scene context: a\nObject detection: b\nHazard assessment: a car\nDriving recommendation: go"
        ok, missing = check_format(text, "full_analysis")
        assert not ok and "severity level" in missing

    def test_hazard_only_ok_and_none(self):
        good = "HAZARD: pedestrian\nLOCATION: right, near\nSEVERITY: HIGH\nACTION: brake"
        assert check_format(good, "hazard_only")[0]
        assert check_format("HAZARD: NONE\nACTION: PROCEED", "hazard_only")[0]

    def test_hazard_only_bad_severity(self):
        ok, missing = check_format("HAZARD: car\nLOCATION: left\nSEVERITY: dangerous\nACTION: stop", "hazard_only")
        assert not ok and missing == ["SEVERITY"]

    def test_depth_aware(self):
        good = ("1. PROXIMITY-RANKED HAZARDS:\n1. car, BLUE, 6 m, HIGH\n2. PRIMARY THREAT: the car\n"
                "3. SAFE-DISTANCE ASSESSMENT: YES, slow traffic")
        assert check_format(good, "depth_aware")[0]
        ok, missing = check_format(good.replace("YES", "maybe"), "depth_aware")
        assert not ok and missing == ["YES / NO / UNCERTAIN"]

    def test_object_count(self):
        good = ("1. vehicle | left | near | stationary\nTOTALS:\n- Vehicles: 1\n- Pedestrians: 0\n"
                "- Cyclists / motorcyclists: 0\n- TOTAL ROAD USERS: 1\nSCENE DENSITY: LOW")
        assert check_format(good, "object_count")[0]
        ok, missing = check_format(good.replace("SCENE DENSITY: LOW", ""), "object_count")
        assert not ok and missing == ["SCENE DENSITY"]
