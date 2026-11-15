# SPDX-License-Identifier: Apache-2.0
"""Adaptive pause scheduling, sentence-end commits and the mark display options."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
import wave

import omlx.transcription.microphone_diarization as mic
from omlx.transcription.diarization import SpeakerTextStream, transcription_events
from omlx.transcription.nonverbal import EVENTS_PROMPT, NONVERBAL_PROMPT, STYLES_PROMPT, render
from omlx.transcription.speech_boundary import SpeechBoundary
from omlx.transcription.streaming_saa import StreamingSpeakerSession
from tests.transcription.test_microphone_diarization import ARTIFACTS, Engine, Socket, interval_previews

CODE = chr(96)


def tone(seconds, amplitude):
    return amplitude.to_bytes(2, 'little', signed=True) * round(16000 * seconds)


def speech(seconds):
    return tone(seconds, 4000)


def quiet(seconds, level=0):
    return tone(seconds, level)


class AdaptivePauseTests(unittest.TestCase):
    def test_fast_speaker_short_pauses_lower_the_trigger(self):
        adaptive, fixed = SpeechBoundary(), SpeechBoundary(adaptive=False)
        for gate in (adaptive, fixed):
            for _ in range(10):
                gate.feed(speech(.5) + quiet(.15))
            gate.feed(speech(.5) + quiet(.42))
        self.assertAlmostEqual(adaptive.silence_seconds, .35)
        self.assertEqual(adaptive.due(1000), 'silence')
        self.assertIsNone(fixed.due(1000), 'fixed 0.6 s would wait longer')

    def test_slow_speaker_long_pauses_raise_the_trigger(self):
        gate = SpeechBoundary()
        for _ in range(8):
            gate.feed(speech(1) + quiet(1))
        gate.feed(speech(1))
        self.assertAlmostEqual(gate.silence_seconds, 1.0)
        gate.feed(quiet(.7))
        self.assertIsNone(gate.due(1000), 'a 0.7 s breath inside a sentence must not cut it')
        gate.feed(quiet(.32))
        self.assertEqual(gate.due(1000), 'silence')

    def test_pause_threshold_stays_within_bounds(self):
        gate = SpeechBoundary()
        for _ in range(10):
            gate.feed(speech(.3) + quiet(3))
        self.assertAlmostEqual(gate.silence_seconds, 1.2)

    def test_noisy_room_noise_floor_is_not_speech(self):
        adaptive, fixed = SpeechBoundary(), SpeechBoundary(adaptive=False)
        for gate in (adaptive, fixed):
            gate.feed(quiet(3, 400))  # fan noise louder than the fixed threshold
            gate.snapshot_started(1)
            gate.feed(speech(1) + quiet(.7, 400))
        self.assertEqual(adaptive.due(1000), 'silence')
        self.assertNotEqual(fixed.due(1000), 'silence')


class SentenceEndTests(unittest.TestCase):
    def test_sentence_end_ignores_trailing_marks_and_quotes(self):
        for text in ('Так.', 'Що?', 'Ну...', 'Добре!»', 'Так. [сміх]', 'Ок. ' + CODE + '<ev:laughter>' + CODE,
                     '**Мовець 1:** Так.\n'):
            self.assertTrue(mic.ends_sentence(text), text)
        for text in ('І далі', 'Так [сміх]', '**Мовець 2:** ну', '', 'число 3,5'):
            self.assertFalse(mic.ends_sentence(text), text)

    def test_period_at_a_window_edge_is_confirmed_only_by_the_longer_decode(self):
        old = 'Я розповів про те, як в період дві тисячі.'
        self.assertIsNone(mic.confirmed_split(old, 'Я розповів про те, як в період дві тисячі сімнадцять. Далі.'))
        longer = 'На Херсонщині кримінал взяв під контроль. Владу спочатку.'
        index = mic.confirmed_split('На Херсонщині кримінал взяв під контроль.', longer)
        self.assertEqual(longer[:index], 'На Херсонщині кримінал взяв під контроль.')
        self.assertIsNone(mic.confirmed_split('Так, звісно.', 'Так, звісно.'), 'nothing after it yet')
        self.assertIsNone(mic.confirmed_split('Зовсім інший текст тут.', 'Abc def ghi. Jkl.'), 'decodes disagree')

    def test_marks_and_headings_do_not_count_as_words(self):
        old = '**Мовець 1:** Ми прийшли [сміх] туди.'
        new = '**Мовець 1:** Ми прийшли [сміх] туди.\n\n**Мовець 2:** А ми ні.'
        self.assertEqual(new[:mic.confirmed_split(old, new)], old)
        self.assertEqual(mic.split_turn(new, mic.confirmed_split(old, new)), (old, '**Мовець 2:** А ми ні.'))

    def test_forced_cut_keeps_the_speaker_heading_with_the_remainder(self):
        old, new = '**Мовець 1:** Ми прийшли туди, і', '**Мовець 1:** Ми прийшли туди, і там було'
        index = mic.confirmed_split(old, new, require_end=False)
        self.assertEqual(mic.split_turn(new, index), (old, '**Мовець 1:** там було'))


class CheckpointTests(unittest.TestCase):
    def test_restore_undoes_state_fields_rebound_by_a_decode(self):
        session = StreamingSpeakerSession()
        session.state = types.SimpleNamespace(fifo='old', frames_processed=1)
        session.chunks = 3
        snapshot = session.checkpoint()
        session.state.fifo, session.state.frames_processed, session.chunks = 'new', 9, 4
        session.restore(snapshot)
        self.assertEqual((session.state.fifo, session.state.frames_processed, session.chunks), ('old', 1, 3))

    def test_tail_is_whole_encoder_groups_ending_at_the_given_audio(self):
        session = StreamingSpeakerSession()
        session.group = 1280
        session.set_tail_pcm16((1000).to_bytes(2, 'little') * 3000)
        self.assertEqual(len(session.tail), 2560)
        self.assertAlmostEqual(float(session.tail[-1]), 1000 / 32768)


class LiveCommitTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, texts, seconds=3, diarize=False, max_pending=None, seen_chunks=None, translate=False):
        socket, engine = Socket(), Engine()
        decoded, done = [], asyncio.Event()
        texts = iter(texts)

        async def inference(engine, path, *args, speaker_session=None, **kwargs):
            try:
                with wave.open(path) as audio:
                    decoded.append(audio.getnframes())
                if speaker_session is not None:
                    seen_chunks.append(speaker_session.chunks)
                    speaker_session.chunks += 1  # what a real encode does
                item = next(texts)
                text, source = item if isinstance(item, tuple) else (item, '')
                yield 'data: ' + json.dumps({'type': 'transcript.text.done', 'text': text,
                                             'source_text': source, 'segments': []})
            finally:
                Path(path).unlink(missing_ok=True)
                done.set()

        patches = [patch.object(mic, 'PREVIEW_SECONDS', 1), patch.object(mic, 'transcription_events', inference)]
        if max_pending is not None:
            patches.append(patch.object(mic, 'MAX_PENDING_SECONDS', max_pending))
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as directory, interval_previews(commit_every=False):
            for item in patches:
                item.start()
            try:
                task = asyncio.create_task(mic.run_microphone_session(
                    socket, engine, 'm', directory, 10_000_000, diarize=diarize, translate=translate))
                for _ in range(seconds):
                    done.clear()
                    await socket.feed({'bytes': b'\x10\x00' * 16000})
                    await asyncio.wait_for(done.wait(), 2)
                await socket.feed({'text': '{"type":"stop"}'})
                await asyncio.wait_for(task, 2)
            finally:
                for item in patches:
                    item.stop()
        partials = [e['text'] for e in socket.sent if e['type'] == 'transcript.partial']
        return decoded, partials, socket.sent[-1]

    async def test_sentence_end_is_committed_once_the_next_decode_confirms_it(self):
        decoded, partials, done = await self._run(
            ['Перше речення.', 'Перше речення. Друге без', 'Друге без кінця. Третє', 'Друге без кінця. Третє.'])
        # [0,1) provisional; [0,2) confirms "речення." and commits it; [1,3) and the Stop tail re-decode from 1 s.
        self.assertEqual(decoded, [16000, 32000, 32000, 32000])
        self.assertIn('Перше речення.', partials)  # provisional text is visible at once
        self.assertIn('Перше речення. Друге без', partials)
        self.assertEqual(done['text'], 'Перше речення. Друге без кінця. Третє.')

    async def test_translation_confirms_sentence_ends_on_the_original_text(self):
        # Re-translations of a growing window differ; the original-language text is compared.
        decoded, partials, done = await self._run([
            ('Перше речення.', 'First sentence.'),
            ('Перше речення, яке. Друге', 'First sentence. Second'),
            ('Друге речення ціле.', 'Second sentence whole.'),
            ('FINAL', 'x'),
        ], translate=True)
        self.assertEqual(decoded[:3], [16000, 32000, 32000], 'the window must stop growing once confirmed')
        self.assertIn('Перше речення.', partials)
        # Committed: the previous preview's translation of exactly the confirmed audio.
        self.assertIn('Перше речення.\nДруге речення ціле.', partials)
        self.assertEqual(done['text'], 'FINAL')

    async def test_long_unfinished_sentence_is_cut_at_the_previous_pause(self):
        decoded, _, done = await self._run(['а б', 'а б в г', 'в г д е', 'д е.'], max_pending=1.5)
        self.assertEqual(decoded, [16000, 32000, 32000, 16000])
        self.assertEqual(done['text'], 'а б в г д е.')

    async def test_empty_redecode_keeps_the_provisional_text(self):
        decoded, _, done = await self._run(['', 'Так.', ''])
        self.assertEqual(decoded, [16000, 16000, 32000])
        self.assertEqual(done['text'], 'Так.')

    async def test_speaker_state_is_rolled_back_for_a_redecoded_window(self):
        seen = []
        decoded, partials, done = await self._run(
            ['**Мовець 1:** а б.', '**Мовець 1:** а б. в г', '**Мовець 1:** в г д.', 'FINAL'],
            diarize=True, seen_chunks=seen)
        self.assertEqual(seen, [0, 0, 1], 'a re-decoded window must not advance the speaker state twice')
        self.assertEqual(decoded, [16000, 32000, 32000, 48000])
        self.assertIn('**Мовець 1:** а б. в г д.', partials)
        self.assertEqual(done['text'], 'FINAL')


class MarkOptionTests(unittest.IsolatedAsyncioTestCase):
    async def _events(self, parts, **kwargs):
        audio = types.SimpleNamespace(_sse_event=lambda x: 'data: ' + json.dumps(x),
                                      _cleanup_tempfile=Mock(), _record_audio_request=Mock())
        seen = {}

        async def stream(path, **kw):
            seen.update(kw)
            for part in parts:
                yield {'text': part, 'generation_tokens': 1}

        engine = types.SimpleNamespace(transcribe_stream=stream)
        with patch.dict(sys.modules, {'omlx.api': types.SimpleNamespace(audio_routes=audio)}):
            events = [json.loads(x[6:]) async for x in transcription_events(engine, 'unused', 'm', 100, **kwargs)]
        return events, seen['prompt']

    async def test_each_option_asks_only_for_its_tokens(self):
        cases = {(True, False): EVENTS_PROMPT, (False, True): STYLES_PROMPT, (True, True): NONVERBAL_PROMPT}
        for (sounds, styles), suffix in cases.items():
            _, prompt = await self._events(['x.'], diarize=False, sounds=sounds, styles=styles)
            self.assertTrue(prompt.endswith(suffix), (sounds, styles))
        _, prompt = await self._events(['x.'], diarize=False)
        self.assertNotIn('<ev:*>', prompt)
        self.assertNotIn('<sty:*>', prompt)

    async def test_raw_tags_show_every_token_verbatim_but_speakers_stay_headings(self):
        events, _ = await self._events(['<spk:0> Так', '<ev:laughter>', ' <sty:stt:flat>ну.<sty:end:flat>'],
                                       diarize=True, raw_tags=True)
        done = events[-1]
        expected = 'Так ' + CODE + '<ev:laughter>' + CODE + ' ' + CODE + '<sty:stt:flat>' + CODE
        self.assertIn('**Мовець 1:**', done['text'])
        self.assertIn(expected, done['text'])
        self.assertIn(CODE + '<sty:end:flat>' + CODE, done['text'])
        self.assertEqual(done['segments'][0]['speaker'], 0)

    def test_render_raw_and_stream_raw_agree_for_split_tokens(self):
        raw = 'Так<ev:laughter>. <sty:stt:calm_reflective>Добре.<sty:end:calm_reflective>'
        whole = render(raw, raw=True)
        self.assertEqual(whole.count(CODE), 6)
        for size in range(1, len(raw) + 1):
            stream = SpeakerTextStream(speakers=False, raw=True)
            parts = [stream.feed(raw[i:i + size]) for i in range(0, len(raw), size)]
            parts.append(stream.feed('', final=True))
            self.assertEqual(''.join(parts), whole, size)

    def test_styles_shown_only_when_requested_and_events_always(self):
        text = '<ev:breath> <sty:stt:positive_affect>Чудово.<sty:end:positive_affect>'
        self.assertEqual(render(text), '[вдих] Чудово.')
        self.assertEqual(render(text, styles=True), '[вдих] [радісно] Чудово.')


if __name__ == '__main__':
    unittest.main()
