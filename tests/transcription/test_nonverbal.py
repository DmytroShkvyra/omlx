# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

import omlx.transcription.microphone_diarization as mic
from omlx.transcription.diarization import SpeakerTextStream, transcription_events
from omlx.transcription.nonverbal import NONVERBAL_PROMPT, render, strip
from omlx.transcription.streaming_saa import speaker_mapping

ARTIFACTS = Path(__file__).resolve().parents[2] / '.artifacts/transcription-tests'
ARTIFACTS.mkdir(parents=True, exist_ok=True)
SAMPLE = '<ev:mouth_noise> <sty:stt:vocal_texture_delivery> Пряности, <sty:end:vocal_texture_delivery> киндер-кубок.'


class RenderTests(unittest.TestCase):
    def test_events_become_ukrainian_marks_and_styles_are_dropped_by_default(self):
        self.assertEqual(render(SAMPLE), '[звук ротом] Пряности, киндер-кубок.')

    def test_styles_are_shown_when_requested_without_span_ends_or_neutral(self):
        self.assertEqual(render(SAMPLE, styles=True), '[звук ротом] [виразно] Пряности, киндер-кубок.')
        self.assertEqual(render('Ну <sty:stt:flat>добре<sty:end:flat>.', styles=True), 'Ну добре.')

    def test_spacing_around_marks_and_punctuation(self):
        self.assertEqual(render('Так<ev:laughter>, звісно.<ev:throat_cough>'), 'Так [сміх], звісно. [кашель]')
        self.assertEqual(render('<spk:0> Добре <ev:breath>\n\nДалі'), '<spk:0> Добре [вдих]\n\nДалі')

    def test_unknown_names_are_readable_and_plain_text_is_untouched(self):
        self.assertEqual(render('a <ev:door_slam> b'), 'a [door slam] b')
        for text in ('звичайний  текст , як є', '<spk:1> текст', 'a < b'):
            self.assertEqual(render(text), text)

    def test_strip_removes_every_event_and_style_token(self):
        self.assertEqual(strip(SAMPLE).strip(), 'Пряности, киндер-кубок.')


class StreamTests(unittest.TestCase):
    def test_tags_split_across_tokens_never_leak(self):
        body = 'Привіт<ev:laughter>. <sty:stt:calm_reflective>Добре.<sty:end:calm_reflective>'
        for speakers in (True, False):
            raw = ('<spk:0>' if speakers else '') + body  # plain ASR has no speaker tags
            for styles in (True, False):
                expected = SpeakerTextStream(speakers, styles).feed(raw, final=True)
                self.assertNotIn('<', expected)
                for size in range(1, len(raw) + 1):
                    stream = SpeakerTextStream(speakers, styles)
                    parts = [stream.feed(raw[i:i + size]) for i in range(0, len(raw), size)]
                    parts.append(stream.feed('', final=True))
                    joined = ''.join(parts)
                    self.assertEqual(joined, expected, size)  # same spacing as rendering at once
                    self.assertNotIn('<', joined, (size, joined))
                    self.assertIn('[сміх]', joined)
                    self.assertEqual('[спокійно]' in joined, styles)
                    self.assertEqual('**Мовець 1:**' in joined, speakers)


class EventsTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, parts, **kwargs):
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
        return events, seen

    async def test_nonverbal_requests_tokens_and_renders_styles(self):
        events, seen = await self._run(['<spk:0> Так', '<sty:stt:positive_affect> чудово', '<ev:laughter>.'],
                                       diarize=True, nonverbal=True)
        self.assertTrue(seen['prompt'].endswith(NONVERBAL_PROMPT))
        done = events[-1]
        self.assertEqual(done['type'], 'transcript.text.done', events)
        self.assertEqual(' '.join(done['text'].split(' ')).replace('  ', ' '),
                         '**Мовець 1:** Так [радісно] чудово [сміх].')
        self.assertEqual(done['segments'], [{'speaker': 0, 'text': 'Так [радісно] чудово [сміх].'}])
        self.assertNotIn('<', done['raw_text'].replace('<spk:0>', ''))

    async def test_default_prompt_is_unchanged_and_spontaneous_events_still_render(self):
        events, seen = await self._run([SAMPLE], diarize=False)
        self.assertNotIn('<ev:*>', seen['prompt'])
        deltas = ''.join(e['delta'] for e in events if e['type'] == 'transcript.text.delta')
        self.assertEqual(deltas, '[звук ротом] Пряности, киндер-кубок.')
        self.assertEqual(events[-1]['text'], '[звук ротом] Пряности, киндер-кубок.')

    async def test_leading_event_before_first_speaker_is_not_missing_markup(self):
        events, _ = await self._run(['<ev:breath> <spk:0> Почнемо.'], diarize=True)
        self.assertEqual(events[-1]['type'], 'transcript.text.done', events)
        self.assertEqual(events[-1]['segments'], [{'speaker': 0, 'text': 'Почнемо.'}])
        events, _ = await self._run(['Без розмітки <spk:0> далі.'], diarize=True)
        self.assertEqual(events[-1]['type'], 'error')


class SpeakerVotingTests(unittest.TestCase):
    def test_event_tokens_do_not_count_as_words(self):
        probs = np.zeros((40, 8), dtype=np.float32)
        probs[:20, 3] = probs[20:, 5] = 0.95
        noisy = '<spk:0> a b <ev:laughter> <ev:laughter> <ev:laughter> <ev:laughter> <spk:1> c d'
        self.assertEqual(speaker_mapping(noisy, probs), {0: 3, 1: 5})


class MicTests(unittest.IsolatedAsyncioTestCase):
    async def test_session_flag_reaches_every_model_pass(self):
        sent, seen = [], []

        class Socket:
            def __init__(self):
                self.q = asyncio.Queue()

            async def receive(self):
                return await self.q.get()

            async def send_json(self, value):
                sent.append(value)

        class Engine:
            def _begin_activity(self, *a, **k):
                return 'x'

            async def _finish_activity(self, value):
                pass

        async def inference(engine, path, *args, **kwargs):
            try:
                seen.append((kwargs.get('sounds', False), kwargs.get('styles', False)))
                yield 'data: ' + json.dumps({'type': 'transcript.text.done', 'text': 'x [сміх]', 'segments': []})
            finally:
                Path(path).unlink(missing_ok=True)

        socket = Socket()
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as directory, patch.object(mic, 'transcription_events', inference):
            await socket.q.put({'bytes': b'\x10\x00' * 3200})
            await socket.q.put({'text': '{"type":"stop"}'})
            await asyncio.wait_for(mic.run_microphone_session(socket, Engine(), 'm', directory, 10_000_000,
                                                              diarize=True, nonverbal=True), 2)
        self.assertEqual(seen, [(True, True)])  # legacy nonverbal = sounds + styles
        self.assertTrue(sent[0]['sounds'] and sent[0]['styles'])
        self.assertEqual(sent[-1]['text'], 'x [сміх]')


if __name__ == '__main__':
    unittest.main()
