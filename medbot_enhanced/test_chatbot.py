# -*- coding: utf-8 -*-
"""
test_chatbot.py — Unit tests for MedBot v2.0
Run with: pytest test_chatbot.py -v
"""

import json
import pytest


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def intents_data():
    """Load intents.json once for all tests."""
    with open("intents.json", "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def all_tags(intents_data):
    return [intent["tag"] for intent in intents_data["intents"]]


# ─────────────────────────────────────────────────────────────────────────────
# 1. intents.json structure tests
# ─────────────────────────────────────────────────────────────────────────────

class TestIntentsJSON:

    def test_intents_file_loads(self, intents_data):
        """intents.json must be valid JSON with an 'intents' key."""
        assert "intents" in intents_data

    def test_minimum_intent_count(self, intents_data):
        """There must be at least 15 intents (original 15 + new diseases)."""
        assert len(intents_data["intents"]) >= 15

    def test_each_intent_has_required_keys(self, intents_data):
        """Every intent must have tag, patterns, and responses."""
        for intent in intents_data["intents"]:
            assert "tag" in intent, f"Missing 'tag' in intent: {intent}"
            assert "patterns" in intent, f"Missing 'patterns' in {intent['tag']}"
            assert "responses" in intent, f"Missing 'responses' in {intent['tag']}"

    def test_no_empty_patterns(self, intents_data):
        """No intent should have an empty patterns list."""
        for intent in intents_data["intents"]:
            assert len(intent["patterns"]) > 0, f"Empty patterns in {intent['tag']}"

    def test_no_empty_responses(self, intents_data):
        """No intent should have an empty responses list."""
        for intent in intents_data["intents"]:
            assert len(intent["responses"]) > 0, f"Empty responses in {intent['tag']}"

    def test_tags_are_unique(self, all_tags):
        """All intent tags must be unique."""
        assert len(all_tags) == len(set(all_tags)), "Duplicate tags found in intents.json"

    def test_new_diseases_present(self, all_tags):
        """New disease intents (COVID-19, Hypertension, Malaria, Heart disease) must exist."""
        required_new = ["COVID19 symptoms", "Hypertension symptoms",
                        "Malaria symptoms", "Heart disease symptoms"]
        for tag in required_new:
            assert tag in all_tags, f"Missing new disease tag: {tag}"

    def test_emergency_intent_present(self, all_tags):
        """An emergency intent must be present."""
        assert "emergency" in all_tags

    def test_consultation_intent_present(self, all_tags):
        """A consultation intent must be present."""
        assert "Consultation" in all_tags

    def test_prevention_intents_present(self, all_tags):
        """Prevention intents must exist for each disease."""
        prevention_tags = [
            "common cold prevention", "fever prevention", "diabetes prevention",
            "depression prevention", "asthma prevention"
        ]
        for tag in prevention_tags:
            assert tag in all_tags, f"Missing prevention tag: {tag}"

    def test_response_strings_not_empty(self, intents_data):
        """No response string should be empty."""
        for intent in intents_data["intents"]:
            for r in intent["responses"]:
                assert r.strip() != "", f"Empty response string in {intent['tag']}"

    def test_pattern_strings_not_empty(self, intents_data):
        """No pattern string should be empty."""
        for intent in intents_data["intents"]:
            for p in intent["patterns"]:
                assert p.strip() != "", f"Empty pattern string in {intent['tag']}"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Emergency keyword detection tests
# ─────────────────────────────────────────────────────────────────────────────

EMERGENCY_KEYWORDS = [
    "chest pain", "heart attack", "can't breathe", "cannot breathe",
    "unconscious", "not breathing", "stroke", "severe pain",
    "emergency", "call ambulance", "dying", "help me now"
]


def is_emergency(message: str) -> bool:
    """Replicate the emergency-check logic from gui.py."""
    lower = message.lower()
    return any(kw in lower for kw in EMERGENCY_KEYWORDS)


class TestEmergencyDetection:

    @pytest.mark.parametrize("message", [
        "I have severe chest pain",
        "I think I am having a heart attack",
        "The patient is unconscious",
        "He is not breathing",
        "I am having a stroke",
        "Please call ambulance now",
        "I cannot breathe properly",
        "This is an emergency",
    ])
    def test_emergency_keywords_detected(self, message):
        assert is_emergency(message), f"Should detect emergency in: {message}"

    @pytest.mark.parametrize("message", [
        "I have a headache",
        "My nose is runny",
        "I have diabetes",
        "Tell me about COVID",
        "What medicines for fever?",
    ])
    def test_non_emergency_not_flagged(self, message):
        assert not is_emergency(message), f"Should NOT detect emergency in: {message}"

    def test_case_insensitive_detection(self):
        assert is_emergency("CHEST PAIN since morning")
        assert is_emergency("Heart Attack symptoms")


# ─────────────────────────────────────────────────────────────────────────────
# 3. BMI Calculator logic tests
# ─────────────────────────────────────────────────────────────────────────────

def calculate_bmi(weight_kg: float, height_cm: float) -> tuple:
    """Pure-function version of BMI calculator for testing."""
    h = height_cm / 100
    bmi = weight_kg / (h ** 2)
    if bmi < 18.5:
        return bmi, "Underweight"
    elif bmi < 25:
        return bmi, "Normal weight"
    elif bmi < 30:
        return bmi, "Overweight"
    else:
        return bmi, "Obese"


class TestBMICalculator:

    def test_underweight(self):
        bmi, cat = calculate_bmi(45, 170)
        assert cat == "Underweight"
        assert bmi < 18.5

    def test_normal_weight(self):
        bmi, cat = calculate_bmi(70, 175)
        assert cat == "Normal weight"
        assert 18.5 <= bmi < 25

    def test_overweight(self):
        bmi, cat = calculate_bmi(85, 170)
        assert cat == "Overweight"
        assert 25 <= bmi < 30

    def test_obese(self):
        bmi, cat = calculate_bmi(110, 170)
        assert cat == "Obese"
        assert bmi >= 30

    def test_bmi_formula_accuracy(self):
        bmi, _ = calculate_bmi(70, 175)
        expected = 70 / (1.75 ** 2)
        assert abs(bmi - expected) < 0.01

    def test_zero_height_raises(self):
        with pytest.raises(ZeroDivisionError):
            calculate_bmi(70, 0)

    def test_boundary_normal_underweight(self):
        """BMI of exactly 18.5 should be 'Normal weight'."""
        # Find weight for height=170 that gives bmi=18.5
        height = 170
        weight = 18.5 * (height / 100) ** 2
        _, cat = calculate_bmi(weight, height)
        assert cat == "Normal weight"


# ─────────────────────────────────────────────────────────────────────────────
# 4. Training script input validation tests
# ─────────────────────────────────────────────────────────────────────────────

class TestTrainingInputs:

    def test_intents_json_readable(self):
        """training_py.py relies on intents.json — must be readable."""
        with open("intents.json") as f:
            data = json.load(f)
        assert isinstance(data, dict)

    def test_all_patterns_are_strings(self, intents_data):
        for intent in intents_data["intents"]:
            for p in intent["patterns"]:
                assert isinstance(p, str), f"Non-string pattern in {intent['tag']}: {p}"

    def test_all_tags_are_strings(self, intents_data):
        for intent in intents_data["intents"]:
            assert isinstance(intent["tag"], str)

    def test_disease_count(self, intents_data):
        """Should have symptom intents for at least 9 diseases."""
        symptom_tags = [i["tag"] for i in intents_data["intents"] if "symptom" in i["tag"].lower()]
        assert len(symptom_tags) >= 9, f"Only {len(symptom_tags)} disease symptom intents found"


# ─────────────────────────────────────────────────────────────────────────────
# 5. Response content quality tests
# ─────────────────────────────────────────────────────────────────────────────

class TestResponseQuality:

    def test_emergency_response_contains_number(self, intents_data):
        """Emergency responses must contain an emergency contact number."""
        for intent in intents_data["intents"]:
            if intent["tag"] == "emergency":
                for r in intent["responses"]:
                    assert "108" in r or "911" in r or "999" in r, \
                        "Emergency response missing contact number"

    def test_consultation_response_contains_url(self, intents_data):
        """Consultation responses must contain a URL."""
        for intent in intents_data["intents"]:
            if intent["tag"] == "Consultation":
                for r in intent["responses"]:
                    assert "http" in r, "Consultation response missing URL"

    def test_prevention_responses_mention_medicine(self, intents_data):
        """Prevention responses should mention medicines or prevention actions."""
        prevention_intents = [i for i in intents_data["intents"]
                              if "prevention" in i["tag"]]
        for intent in prevention_intents:
            for r in intent["responses"]:
                has_content = any(word in r.lower() for word in
                                  ["medicine", "prevention", "food", "avoid", "wash",
                                   "vaccine", "doctor", "consult"])
                assert has_content, f"Prevention response seems empty in {intent['tag']}"

    def test_symptom_responses_contain_diagnosis(self, intents_data):
        """Symptom responses should indicate what condition the user may have."""
        symptom_intents = [i for i in intents_data["intents"]
                           if "symptom" in i["tag"].lower()]
        for intent in symptom_intents:
            for r in intent["responses"]:
                has_diagnosis = any(word in r.lower() for word in
                                    ["suffering", "experiencing", "symptoms", "condition"])
                assert has_diagnosis, f"Symptom response missing diagnosis indicator in {intent['tag']}"
