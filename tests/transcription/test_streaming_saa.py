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
from omlx.transcription.diarization import transcription_events
from omlx.transcription.streaming_saa import StreamingSpeakerSession, relabel, speaker_mapping
from tests.transcription.test_microphone_diarization import interval_previews

ARTIFACTS = Path(__file__).resolve().parents[2] / '.artifacts/transcription-tests'
ARTIFACTS.mkdir(parents=True, exist_ok=True)


def activity(*runs, slots=8):
    """runs: (frames, slot) in order -> (frames, slots) probabilities."""
    rows = []
    for frames, slot in runs:
        row = np.zeros(slots, dtype=np.float32)
        if slot is not None:
            row[slot] = 0.95
        rows.extend([row] * frames)
    return np.stack(rows)


class RelabelTests(unittest.TestCase):
    def test_local_tags_take_the_persistent_slot_heard_under_their_words(self):
        probs = activity((20, 3), (5, None), (20, 5))
        text = '<spk:0> one two three four <spk:1> five six seven eight'
        self.assertEqual(relabel(text, probs), '<spk:3> one two three four <spk:5> five six seven eight')

    def test_chunk_local_numbering_restart_is_undone(self):
        # Next chunk: the decoder again calls whoever speaks first speaker 0.
        probs = activity((20, 5), (20, 3))
        text = '<spk:0> five six seven eight <spk:1> one two three four'
        self.assertEqual(relabel(text, probs), '<spk:5> five six seven eight <spk:3> one two three four')

    def test_upload_keeps_the_continuing_speaker_at_a_window_boundary(self):
        session = StreamingSpeakerSession()
        session.last_probs = activity((20, 1))
        self.assertEqual(session.relabel('<spk:1> Початок фрази.', upload=True), '<spk:1> Початок фрази.')
        session.last_probs = activity((20, 1), (25, 0))
        text = '<spk:0> Так. <spk:1> Продовжу цю фразу тут. <spk:0> Тепер інший голос.'
        self.assertEqual(session.relabel(text, upload=True),
                         '<spk:1> Так. <spk:1> Продовжу цю фразу тут. <spk:0> Тепер інший голос.')

    def test_silence_does_not_shift_words_onto_the_wrong_speaker(self):
        probs = activity((10, 2), (60, None), (10, 4))
        self.assertEqual(speaker_mapping('<spk:0> a b <spk:1> c d', probs), {0: 2, 1: 4})

    def test_more_local_tags_than_active_slots_fall_back_to_the_best_slot(self):
        probs = activity((30, 1))
        self.assertEqual(speaker_mapping('<spk:0> a b <spk:1> c d', probs), {0: 1, 1: 1})

    def test_untagged_or_unknown_activity_leaves_text_unchanged(self):
        self.assertEqual(relabel('plain words', activity((5, 1))), 'plain words')
        self.assertEqual(relabel('<spk:0> words', None), '<spk:0> words')
        self.assertEqual(StreamingSpeakerSession().relabel('<spk:2> x'), '<spk:2> x')


class Session:
    def __init__(self, mapping):
        self.mapping, self.calls = mapping, 0

    def relabel(self, text):
        self.calls += 1
        for local, slot in self.mapping.items():
            text = text.replace(f'<spk:{local}>', f'<spk:#{slot}>')
        return text.replace('#', '')


class TranscriptionEventsTests(unittest.IsolatedAsyncioTestCase):
    async def _events(self, session, diarize=True):
        audio = types.SimpleNamespace(_sse_event=lambda x: 'data: ' + json.dumps(x),
                                      _cleanup_tempfile=Mock(), _record_audio_request=Mock())
        seen = {}

        async def stream(path, **kwargs):
            seen.update(kwargs)
            for part in ('<spk:', '0> Hello there. ', '<spk:1> Hi.'):
                yield {'text': part, 'generation_tokens': 3}

        engine = types.SimpleNamespace(transcribe_stream=stream)
        with patch.dict(sys.modules, {'omlx.api': types.SimpleNamespace(audio_routes=audio)}):
            events = [json.loads(x[6:]) async for x in transcription_events(
                engine, 'unused', 'test', 100, diarize=diarize, speaker_session=session)]
        return events, seen

    async def test_session_reaches_the_engine_and_relabels_before_segments(self):
        session = Session({0: 4, 1: 6})
        events, seen = await self._events(session)
        self.assertIs(seen['speaker_session'], session)
        self.assertEqual(seen['task'], 'saa')
        self.assertFalse(any(e['type'] == 'transcript.text.delta' for e in events))
        done = events[-1]
        self.assertEqual(done['type'], 'transcript.text.done')
        self.assertEqual([s['speaker'] for s in done['segments']], [4, 6])
        self.assertIn('**Мовець 5:** Hello there.', ' '.join(done['text'].split(' ')).replace('  ', ' '))
        self.assertEqual(session.calls, 1)

    async def test_without_session_deltas_stream_as_before(self):
        events, seen = await self._events(None)
        self.assertNotIn('speaker_session', seen)
        self.assertTrue(any(e['type'] == 'transcript.text.delta' for e in events))

    async def test_session_is_ignored_for_plain_asr(self):
        session = Session({0: 4})
        events, seen = await self._events(session, diarize=False)
        self.assertNotIn('speaker_session', seen)
        self.assertEqual(session.calls, 0)


class Socket:
    def __init__(self):
        self.incoming, self.sent = asyncio.Queue(), []

    async def receive(self):
        return await self.incoming.get()

    async def send_json(self, value):
        self.sent.append(value)

    async def feed(self, value):
        await self.incoming.put(value)


class Engine:
    def __init__(self):
        self.active = set()

    def _begin_activity(self, *args, **kwargs):
        self.active.add('x')
        return 'x'

    async def _finish_activity(self, value):
        self.active.discard(value)


class MicrophoneSessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_session_for_previews_and_none_for_the_final_pass(self):
        socket, engine = Socket(), Engine()
        sessions, done_preview = [], asyncio.Event()
        texts = iter(['\n\n**Мовець 1:** a b.', '**Мовець 1:** c d.\n\n**Мовець 2:** e.', 'FINAL'])

        async def inference(engine, path, *args, speaker_session=None, **kwargs):
            try:
                sessions.append(speaker_session)
                yield 'data: ' + json.dumps({'type': 'transcript.text.done', 'text': next(texts), 'segments': []})
            finally:
                Path(path).unlink(missing_ok=True)
                done_preview.set()

        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as directory, interval_previews(), \
                patch.object(mic, 'PREVIEW_SECONDS', 1), patch.object(mic, 'transcription_events', inference):
            task = asyncio.create_task(mic.run_microphone_session(socket, engine, 'm', directory, 10_000_000))
            for _ in range(2):
                done_preview.clear()
                await socket.feed({'bytes': b'\x10\x00' * 16000})
                await asyncio.wait_for(done_preview.wait(), 2)
            await socket.feed({'text': '{"type":"stop"}'})
            await asyncio.wait_for(task, 2)
        self.assertIsInstance(sessions[0], StreamingSpeakerSession)
        self.assertIs(sessions[0], sessions[1])
        self.assertIsNone(sessions[2])
        partials = [e['text'] for e in socket.sent if e['type'] == 'transcript.partial']
        # The turn continuing across the chunk boundary keeps a single heading.
        self.assertIn('**Мовець 1:** a b. c d.\n\n**Мовець 2:** e.', partials)
        self.assertEqual(socket.sent[-1]['text'], 'FINAL')

    async def test_visual_sessions_do_not_use_streaming_speaker_state(self):
        socket, engine = Socket(), Engine()
        sessions = []

        class Visual:
            pending, version = False, 0

            def metadata(self):
                return {}

        async def inference(engine, path, *args, speaker_session=None, **kwargs):
            try:
                sessions.append(speaker_session)
                yield 'data: ' + json.dumps({'type': 'transcript.text.done', 'text': 'x', 'segments': [],
                                             'visual': {'processed_version': 0}})
            finally:
                Path(path).unlink(missing_ok=True)

        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as directory, patch.object(mic, 'transcription_events', inference):
            await socket.feed({'bytes': b'\x10\x00' * 1600})
            await socket.feed({'text': '{"type":"stop"}'})
            await asyncio.wait_for(mic.run_microphone_session(socket, engine, 'm', directory, 10_000_000,
                                                              visual=Visual()), 2)
        self.assertEqual(sessions, [None])


if __name__ == '__main__':
    unittest.main()
