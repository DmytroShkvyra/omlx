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


class FillerTests(unittest.TestCase):
    def speak(self, text, fillers='pause'):
        return higgs_turn(annotate(text, False)[0], fillers)

    def test_mid_sentence_hesitation_becomes_a_pause(self):
        self.assertEqual(self.speak('Так, е, ну добре.'), 'Так, <|prosody:pause|> ну добре.')
        self.assertEqual(self.speak('Я е-е думаю, що так.'), 'Я <|prosody:pause|> думаю, що так.')
        self.assertEqual(self.speak('А ми, е, ммм, прийшли.'), 'А ми, <|prosody:pause|> прийшли.')
        self.assertEqual(self.speak('Добре, uh, ok.'), 'Добре, <|prosody:pause|> ok.')
        self.assertEqual(self.speak('Тож, я е-м створюю.'), 'Тож, я <|prosody:pause|> створюю.')
        self.assertEqual(self.speak('Е-м. Ні, ні.'), 'Ні, ні.')

    def test_hesitation_at_a_sentence_edge_is_removed_without_a_stray_comma(self):
        self.assertEqual(self.speak('Е, ну, пост.'), 'Ну, пост.')
        self.assertEqual(self.speak('Так, е.'), 'Так.')
        self.assertEqual(self.speak('Так, е...'), 'Так.')
        self.assertEqual(self.speak('Так. Хм. Добре.'), 'Так. Добре.')
        self.assertEqual(self.speak('Е'), '')

    def test_real_words_and_units_stay(self):
        for text in ('А ми прийшли.', 'Відстань 5 м, а потім.', 'Ну да, мама, ем-ес.'):
            self.assertEqual(self.speak(text), text)

    def test_marks_keep_their_place_and_pauses_do_not_double(self):
        self.assertEqual(self.speak('Ну ем <ev:laughter>, гаразд.'), 'Ну <|sfx:laughter|>Ха-ха, гаразд.')
        self.assertEqual(self.speak('Ну, е <ev:pause_timing> добре.'), 'Ну, <|prosody:pause|> добре.')
        self.assertEqual(self.speak('<sty:stt:positive_affect> Е, чудово! <sty:end:positive_affect> А тепер ні.'),
                         '<|emotion:enthusiasm|>Чудово! А тепер ні.')

    def test_keep_and_drop(self):
        self.assertEqual(self.speak('Так, е, ну добре.', 'keep'), 'Так, е, ну добре.')
        self.assertEqual(self.speak('Так, е, ну добре.', 'drop'), 'Так, ну добре.')
        self.assertEqual(higgs_script(annotate('Так, е, ну.', False), 'keep')[0]['text'], 'Так, е, ну.')


if __name__ == '__main__':
    unittest.main()
