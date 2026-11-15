# SPDX-License-Identifier: Apache-2.0
"""Nemotron annotations -> Higgs Audio v3 control-tag text."""
import unittest

from omlx.transcription.nonverbal import annotate, higgs_script, higgs_turn


class HiggsTests(unittest.TestCase):
    def test_inline_sfx_follow_punctuation_and_carry_a_written_sound(self):
        turn = annotate('Так <ev:laughter>, звісно. Ми прийдемо завтра. <ev:throat_cough>', False)[0]
        self.assertEqual(higgs_turn(turn),
                         'Так, <|sfx:laughter|>Ха-ха, звісно. Ми прийдемо завтра. <|sfx:cough|>Кхе.')

    def test_styles_become_sentence_level_tags_on_every_sentence_of_the_span(self):
        turn = annotate('<sty:stt:positive_affect> Чудово! Дякую. <sty:end:positive_affect> А тепер ні.', False)[0]
        self.assertEqual(higgs_turn(turn),
                         '<|emotion:enthusiasm|>Чудово! <|emotion:enthusiasm|>Дякую. А тепер ні.')

    def test_shout_colours_its_sentence_and_pauses_stay_inline(self):
        turn = annotate('А потім <ev:shout_exclaim> стоп! Ну <ev:pause_timing> добре.', False)[0]
        self.assertEqual(higgs_turn(turn), '<|style:shouting|>А потім стоп! Ну <|prosody:pause|> добре.')

    def test_unsupported_marks_and_edge_pauses_are_dropped(self):
        turn = annotate('<ev:breath> <ev:mouth_noise> Так. <ev:effort_strain> Ні. <ev:breath>', False)[0]
        self.assertEqual(higgs_turn(turn), 'Так. Ні.')

    def test_script_keeps_speakers(self):
        script = higgs_script(annotate('<spk:0> Так <ev:laughter>. <spk:1> Ні.', True))
        self.assertEqual(script, [{'speaker': 0, 'text': 'Так. <|sfx:laughter|>Ха-ха.'},
                                  {'speaker': 1, 'text': 'Ні.'}])


if __name__ == '__main__':
    unittest.main()
