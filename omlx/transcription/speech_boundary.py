# SPDX-License-Identifier: Apache-2.0
"""Cheap PCM16 pause detection for scheduling, not ASR or speaker attribution.

Fork modification (#adaptive-pause): both thresholds adapt to the session.

* Loudness: a frame is speech when its energy is well above the room's noise
  floor (a low percentile of the last ~10 s of frame energies), bounded by
  absolute limits so silence or a loud fan cannot make the gate deaf or
  trigger-happy.
* Pause length: speakers pause briefly inside a sentence and longer between
  sentences. Recent pause lengths are recorded; the silence that schedules a
  preview is a high percentile of them, so it follows the speaker's tempo and
  tends to fire on sentence-final pauses rather than between words. Until
  enough pauses are heard, the configured silence_seconds is used.

Whether the decoded text actually ends a sentence is decided by the caller
(microphone_diarization), which keeps unfinished sentences provisional.
"""
from array import array
from collections import deque
import sys

FRAME_SECONDS = .02
NOISE_WINDOW_SECONDS = 10
NOISE_PERCENTILE = .1
NOISE_UPDATE_FRAMES = 25          # recompute the floor every 0.5 s
SPEECH_OVER_NOISE = 8.0           # ≈ +9 dB over the noise floor
MIN_RMS, MAX_RMS = .004, .05      # absolute bounds of the speech threshold
MIN_PAUSE_SECONDS = .08           # shorter gaps are part of a word
PAUSE_HISTORY = 40
MIN_PAUSES_FOR_ADAPTATION = 6
PAUSE_PERCENTILE = .85  # best sentence-end hit rate on real recordings (.75/.85/.9 tried)
MIN_SILENCE_SECONDS, MAX_SILENCE_SECONDS = .35, 1.2


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


class SpeechBoundary:
    def __init__(self, sample_rate=16000, max_seconds=4, silence_seconds=.6, rms_threshold=.01,
                 adaptive=True):
        self.sample_rate = sample_rate
        self.frame_samples = round(sample_rate * FRAME_SECONDS)
        self.max_bytes = round(sample_rate * max_seconds) * 2
        self.default_silence_samples = round(sample_rate * silence_seconds)
        self.silence_samples = self.default_silence_samples
        self.fixed_energy = (32768 * rms_threshold) ** 2
        self.energy_threshold = self.fixed_energy
        self.adaptive = adaptive
        self.energies = deque(maxlen=round(NOISE_WINDOW_SECONDS / FRAME_SECONDS))
        self.frames_since_floor = 0
        self.pauses = deque(maxlen=PAUSE_HISTORY)
        self.pending = b''
        self.quiet_samples = 0
        self.has_speech = False
        self.heard_speech = False  # ever, for pause statistics
        self.last_snapshot = 0

    @property
    def silence_seconds(self):
        return self.silence_samples / self.sample_rate

    def _update_floor(self):
        floor = _percentile(self.energies, NOISE_PERCENTILE)
        low, high = (32768 * MIN_RMS) ** 2, (32768 * MAX_RMS) ** 2
        self.energy_threshold = min(high, max(low, floor * SPEECH_OVER_NOISE))

    def _record_pause(self, samples):
        if samples < MIN_PAUSE_SECONDS * self.sample_rate:
            return
        self.pauses.append(samples)
        if self.adaptive and len(self.pauses) >= MIN_PAUSES_FOR_ADAPTATION:
            target = _percentile(self.pauses, PAUSE_PERCENTILE)
            low = round(MIN_SILENCE_SECONDS * self.sample_rate)
            high = round(MAX_SILENCE_SECONDS * self.sample_rate)
            self.silence_samples = min(high, max(low, target))

    def feed(self, pcm):
        self.pending += pcm
        frame_bytes = self.frame_samples * 2
        end = len(self.pending) // frame_bytes * frame_bytes
        for offset in range(0, end, frame_bytes):
            values = array('h', self.pending[offset:offset + frame_bytes])
            if sys.byteorder != 'little':
                values.byteswap()
            energy = sum(value * value for value in values) / len(values)
            if self.adaptive:
                self.energies.append(energy)
                self.frames_since_floor += 1
                if self.frames_since_floor >= NOISE_UPDATE_FRAMES:
                    self.frames_since_floor = 0
                    self._update_floor()
            if energy >= self.energy_threshold:
                if self.heard_speech and self.quiet_samples:
                    self._record_pause(self.quiet_samples)
                self.has_speech = self.heard_speech = True
                self.quiet_samples = 0
            else:
                self.quiet_samples += self.frame_samples
        self.pending = self.pending[end:]

    def due(self, audio_bytes):
        if not self.has_speech or audio_bytes <= self.last_snapshot:
            return None
        if self.quiet_samples >= self.silence_samples:
            return 'silence'
        if audio_bytes - self.last_snapshot >= self.max_bytes:
            return 'max_interval'
        return None

    def snapshot_started(self, audio_bytes):
        self.last_snapshot = audio_bytes
        self.has_speech = False
        # Keep quiet_samples: the pause in progress still counts towards the
        # pause statistics when speech resumes.
