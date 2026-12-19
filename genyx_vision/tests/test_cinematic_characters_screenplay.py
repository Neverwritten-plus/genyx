"""Tests for the cinematic contract, character profiles and the screenplay."""

from __future__ import annotations

import unittest

from genyx_vision.characters import (
    PROFILES,
    apply_profiles,
    consistency_report,
    get_profile,
    mention_in,
)
from genyx_vision.cinematic import expand_cinematic, parse_cinematic
from genyx_vision.screenplay import parse_screenplay

SCREENPLAY = """INT. LIGHTHOUSE - NIGHT

The black water below. ELIAS stands at the rail.

ELIAS
    We are not the first.

CLOSE ON Elias's face.

ELARA
    Then we will not be the last.

EXT. CLIFF - DAWN

The sea, grey and flat.
"""


class CinematicTests(unittest.TestCase):
    def test_a_camera_move_becomes_words(self):
        result = expand_cinematic("a woman smiles, dolly in")
        self.assertIn("slow push in", result.expanded)

    def test_the_subject_is_never_rewritten(self):
        subject = "a woman in a red coat smiles at the camera"
        result = expand_cinematic(subject)
        self.assertTrue(result.expanded.startswith(subject))

    def test_an_instruction_is_not_repeated(self):
        # "push in" and "dolly in" are the same instruction, so a prompt that
        # says both is still described once.
        result = expand_cinematic("a push in on a woman, dolly in")
        self.assertEqual(
            result.expanded.lower().count("the camera moves forward toward"), 1
        )

    def test_synonyms_are_recognised(self):
        self.assertIn("dolly in", parse_cinematic("a push in on the face")["terms"])

    def test_the_parse_reports_shot_size_and_movement(self):
        parsed = parse_cinematic("a close-up, handheld, golden hour light")
        self.assertEqual(parsed["shot_size"], "close-up")
        self.assertEqual(parsed["movement"], "handheld")
        self.assertEqual(parsed["lighting"], "golden hour")

    def test_an_empty_prompt_is_left_alone(self):
        result = expand_cinematic("")
        self.assertEqual(result.expanded, "")

    def test_an_unsupported_instruction_is_reported(self):
        result = expand_cinematic("a man walks, match the previous shot's camera")
        self.assertTrue(result.unknown)


class CharacterTests(unittest.TestCase):
    def test_every_character_has_an_identity(self):
        for key, profile in PROFILES.items():
            self.assertTrue(profile.identity.strip(), key)
            self.assertGreater(len(profile.identity), 30, key)

    def test_the_same_character_keeps_the_same_face(self):
        elias = get_profile("elias")
        elara = get_profile("elara")
        self.assertNotEqual(elias.stable_block, elara.stable_block)

    def test_a_costume_change_does_not_change_the_face(self):
        elias = get_profile("elias")
        changed = elias.with_wardrobe("a red leather jacket")
        self.assertEqual(elias.stable_block, changed.stable_block)
        self.assertNotEqual(elias.wardrobe, changed.wardrobe)

    def test_an_expression_change_does_not_change_the_face(self):
        elias = get_profile("elias")
        changed = elias.with_expression("a broad open laugh")
        self.assertEqual(elias.stable_block, changed.stable_block)

    def test_a_name_in_a_prompt_is_expanded(self):
        prompt = apply_profiles("Elias walks towards the camera")
        self.assertIn("greying temple", prompt)
        self.assertTrue(prompt.startswith("Elias walks towards the camera"))

    def test_an_unknown_name_is_left_alone(self):
        self.assertEqual(apply_profiles("A stranger walks by"), "A stranger walks by")

    def test_aliases_find_the_character(self):
        self.assertEqual(get_profile("nova").name, "NOVA")
        self.assertEqual(len(mention_in("ELIAS and NOVA stand together")), 2)

    def test_the_report_counts_the_characters(self):
        report = consistency_report("Elias faces NOVA")
        self.assertEqual(report["count"], 2)
        self.assertTrue(report["consistent"])


class ScreenplayTests(unittest.TestCase):
    def test_the_scenes_are_found(self):
        production = parse_screenplay(SCREENPLAY)
        self.assertEqual(len(production.scenes), 2)
        self.assertIn("LIGHTHOUSE - NIGHT", production.scenes)

    def test_the_characters_are_found(self):
        production = parse_screenplay(SCREENPLAY)
        self.assertEqual(production.characters, ["ELIAS", "ELARA"])

    def test_the_dialogue_is_attached_to_the_right_shot(self):
        production = parse_screenplay(SCREENPLAY)
        speaking = [shot for shot in production.shots if shot.dialogue]
        self.assertEqual(len(speaking), 2)
        self.assertEqual(speaking[0].character, "ELIAS")
        self.assertIn("not the first", speaking[0].dialogue)
        self.assertEqual(speaking[1].character, "ELARA")

    def test_a_camera_note_becomes_its_own_shot(self):
        production = parse_screenplay(SCREENPLAY)
        with_camera = [shot for shot in production.shots if shot.camera]
        self.assertEqual(len(with_camera), 1)
        self.assertIn("CLOSE ON", with_camera[0].camera)

    def test_a_character_shot_carries_the_identity(self):
        production = parse_screenplay(SCREENPLAY)
        elias = [shot for shot in production.shots if shot.character == "ELIAS"][0]
        self.assertIn("greying temple", elias.prompt)

    def test_every_shot_has_a_prompt(self):
        production = parse_screenplay(SCREENPLAY)
        for shot in production.shots:
            self.assertTrue(shot.prompt.strip(), shot.index)

    def test_shots_know_what_they_follow(self):
        production = parse_screenplay(SCREENPLAY)
        self.assertEqual(production.shots[0].continuity_from, "")
        self.assertTrue(production.shots[1].continuity_from)

    def test_an_unknown_character_is_reported(self):
        production = parse_screenplay("INT. ROOM - DAY\n\nSTRANGER\n    Hello.\n")
        self.assertTrue(production.warnings)

    def test_an_empty_screenplay_is_harmless(self):
        production = parse_screenplay("")
        self.assertEqual(production.shots, [])


if __name__ == "__main__":
    unittest.main()
