# SPDX-License-Identifier: Apache-2.0
"""Marks survive re-decodes and the final pass, and are exported as TTS metadata."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import AsyncMock, Mock, patch
import wave

import omlx.transcription.microphone_diarization as mic
from omlx.transcription.diarization import transcription_events
from omlx.transcription.nonverbal import annotate, insert_marks, merge, split_raw
from tests.transcription.test_microphone_diarization import ARTIFACTS, Engine, Socket, interval_previews

CODE = chr(96)
DONOR = '<spk:0> <ev:breath> Так <ev:laughter>, звісно. <sty:stt:calm_reflective> Ми прийдемо <sty:end:calm_reflective> завтра. <ev:throat_cough>'


class MergeTests(unittest.TestCase):
    def test_marks_dropped_by_a_redecode_are_restored_in_place(self):
        merged = merge('<spk:0> Так, звісно. Ми прийдемо завтра.', DONOR)
        self.assertEqual(merged, DONOR)

    def test_merge_is_idempotent_and_never_duplicates(self):
        once = merge('<spk:0> Так <ev:laughter>, звісно. Ми прийдемо завтра.', DONOR)
        self.assertEqual(once.count('<ev:laughter>'), 1)
        self.assertEqual(merge(once, DONOR), once)

    def test_unaligned_text_gets_nothing(self):
        self.assertEqual(merge('Зовсім інше речення тут', DONOR), 'Зовсім інше речення тут')
        self.assertEqual(merge('Так, звісно.', ''), 'Так, звісно.')

    def test_partial_overlap_keeps_marks_of_the_shared_words_only(self):
        # The next window starts in the middle of the donor's text.
        merged = merge('Ми прийдемо завтра. А потім ще.', DONOR)
        self.assertEqual(merged, '<sty:stt:calm_reflective> Ми прийдемо <sty:end:calm_reflective> завтра. '
                                 '<ev:throat_cough> А потім ще.')


class AnnotateTests(unittest.TestCase):
    def test_turns_have_clean_text_mark_positions_and_style_spans(self):
        turns = annotate(DONOR + ' <spk:1> Ні.', True)
        self.assertEqual([t['speaker'] for t in turns], [0, 1])
        first = turns[0]
        self.assertEqual(first['text'], 'Так, звісно. Ми прийдемо завтра.')
        self.assertEqual([(m['tag'], m['word']) for m in first['marks']], [
            ('<ev:breath>', 0), ('<ev:laughter>', 1), ('<sty:stt:calm_reflective>', 2),
            ('<sty:end:calm_reflective>', 4), ('<ev:throat_cough>', 5)])
        self.assertEqual(first['marks'][1]['label'], 'сміх')
        self.assertEqual(first['marks'][1]['kind'], 'event')
        self.assertEqual(first['spans'], [{'style': 'calm_reflective', 'label': 'спокійно',
                                           'start_word': 2, 'end_word': 4}])
        self.assertEqual(turns[1], {'speaker': 1, 'text': 'Ні.', 'marks': [], 'spans': []})

    def test_unclosed_style_runs_to_the_end_of_the_turn(self):
        turn = annotate('<sty:stt:positive_affect> Чудово, дякую.', False)[0]
        self.assertEqual(turn['spans'][0]['end_word'], 2)

    def test_marks_go_back_into_a_translation_proportionally(self):
        note = annotate('Так <ev:laughter>, звісно, ми прийдемо.', False)[0]
        self.assertEqual(insert_marks('Yes, of course, we will come.', note['marks'], 4),
                         'Yes, <ev:laughter> of course, we will come.')

    def test_split_raw_matches_word_counts_and_keeps_the_speaker(self):
        self.assertEqual(split_raw('<spk:0> Так <ev:laughter>, звісно. Ми прийдемо <spk:1> Ні.', 2),
                         ('<spk:0> Так <ev:laughter>, звісно.', '<spk:0> Ми прийдемо <spk:1> Ні.'))


class EventsTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, parts, **kwargs):
        audio = types.SimpleNamespace(_sse_event=lambda x: 'data: ' + json.dumps(x),
                                      _cleanup_tempfile=Mock(), _record_audio_request=Mock())

        async def stream(path, **kw):
            for part in parts:
                yield {'text': part, 'generation_tokens': 1}

        engine = types.SimpleNamespace(transcribe_stream=stream)
        with patch.dict(sys.modules, {'omlx.api': types.SimpleNamespace(audio_routes=audio)}):
            return [json.loads(x[6:]) async for x in transcription_events(engine, 'unused', 'm', 100, **kwargs)]

    async def test_donor_marks_reach_display_model_text_and_annotations(self):
        events = await self._run(['<spk:0> Так, звісно. Ми прийдемо завтра.'], diarize=True, mark_donor=DONOR)
        done = events[-1]
        self.assertEqual(done['model_text'], DONOR)
        self.assertIn('Так [сміх], звісно.', done['text'])
        self.assertEqual(done['annotations'][0]['marks'][1]['name'], 'laughter')

    async def test_raw_display_keeps_the_merged_tokens(self):
        events = await self._run(['Так, звісно.'], diarize=False, raw_tags=True,
                                 mark_donor='Так <ev:laughter>, звісно.')
        self.assertEqual(events[-1]['text'], 'Так ' + CODE + '<ev:laughter>' + CODE + ', звісно.')

    async def test_translator_gets_clean_text_and_marks_come_back(self):
        translator = AsyncMock(side_effect=lambda turns, *a, **k: [
            {**t, 'text': {'Так, звісно.': 'Yes, of course.'}[t['text']]} for t in turns])
        with patch('omlx.transcription.translation.translate_turns', new=translator), \
                patch('omlx.transcription.translation.validate_language'):
            events = await self._run(['<spk:0> Так <ev:laughter>, звісно.'], diarize=True, translate=True,
                                     target_language='English', translation_model='t')
        self.assertEqual(translator.await_args.args[0][0]['text'], 'Так, звісно.')
        done = events[-1]
        self.assertEqual(done['type'], 'transcript.text.done', events)
        self.assertIn('Yes, [сміх] of course.', done['text'])
        note = done['translation_annotations'][0]
        self.assertEqual((note['speaker'], note['text']), (0, 'Yes, of course.'))
        self.assertTrue(note['marks'][0]['approximate'])
        self.assertEqual(done['model_text'], '<spk:0> Так <ev:laughter>, звісно.')


class LiveKeepTests(unittest.IsolatedAsyncioTestCase):
    async def test_redecode_and_final_pass_receive_the_earlier_marks(self):
        socket, engine = Socket(), Engine()
        donors, done = [], asyncio.Event()
        outputs = iter([
            {'text': '**Мовець 1:** Так [сміх], звісно', 'model_text': '<spk:0> Так <ev:laughter>, звісно'},
            {'text': '**Мовець 1:** Так [сміх], звісно. Далі', 'model_text': '<spk:0> Так <ev:laughter>, звісно. Далі'},
            {'text': '**Мовець 1:** Далі все.', 'model_text': '<spk:0> Далі все.'},
            {'text': 'FINAL', 'model_text': '<spk:0> Так <ev:laughter>, звісно. Далі все.',
             'annotations': [{'speaker': 0, 'text': 'Так, звісно. Далі все.', 'marks': [], 'spans': []}]},
        ])

        async def inference(engine, path, *args, mark_donor=None, **kwargs):
            try:
                donors.append(mark_donor)
                item = next(outputs)
                yield 'data: ' + json.dumps({'type': 'transcript.text.done', 'segments': [], 'source_text': '', **item})
            finally:
                Path(path).unlink(missing_ok=True)
                done.set()

        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as directory, interval_previews(commit_every=False), \
                patch.object(mic, 'PREVIEW_SECONDS', 1), patch.object(mic, 'transcription_events', inference):
            task = asyncio.create_task(mic.run_microphone_session(socket, engine, 'm', directory, 10_000_000,
                                                                 diarize=True, sounds=True))
            for _ in range(3):
                done.clear()
                await socket.feed({'bytes': b'\x10\x00' * 16000})
                await asyncio.wait_for(done.wait(), 2)
            await socket.feed({'text': '{"type":"stop"}'})
            await asyncio.wait_for(task, 2)
        # Re-decode of the pending window gets the previous decode as donor; after
        # the confirmed split the remainder is the donor; the final pass gets everything.
        self.assertEqual(donors[0], None)
        self.assertEqual(donors[1], '<spk:0> Так <ev:laughter>, звісно')
        self.assertEqual(donors[2], '<spk:0> Далі')
        self.assertEqual(donors[3], '<spk:0> Так <ev:laughter>, звісно. <spk:0> Далі все.')
        final = socket.sent[-1]
        self.assertEqual(final['model_text'], '<spk:0> Так <ev:laughter>, звісно. Далі все.')
        self.assertIn('annotations', final)


if __name__ == '__main__':
    unittest.main()
