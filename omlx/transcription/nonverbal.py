# SPDX-License-Identifier: Apache-2.0
# Fork modification: readable Nemotron non-speech and speaking-style marks.
"""Nemotron special tokens for non-speech events and speaking style.

The checkpoint can emit <ev:*> event tokens (laughter, cough, breath, ...) and
<sty:stt:*> ... <sty:end:*> style spans. The rich prompt asks for them, but
they also appear spontaneously in plain ASR/SAA output. Because decoding keeps
special tokens (speaker tags are special tokens too), they reached the UI raw.

By default events are shown as short Ukrainian marks such as [сміх] and style
spans are dropped. With styles=True (the "non-speech and style" option, which
also requests the tokens via NONVERBAL_PROMPT) a style span start is shown
too, for example [спокійно]; span ends and the neutral style are dropped.
"""
import re

NONVERBAL_PROMPT = (' Use <ev:*> and <sty:*> special tokens to recognize all non-speech '
                    'verbatims and speaking style.')

EVENTS = {
    'breath': 'вдих',
    'crying': 'плач',
    'effort_strain': 'напруження',
    'gesture_noise': 'шум рухів',
    'laughter': 'сміх',
    'mouth_noise': 'звук ротом',
    'music_vocal': 'спів',
    'pause_timing': 'пауза',
    'shout_exclaim': 'вигук',
    'throat_cough': 'кашель',
}
STYLES = {
    'anger_contempt': 'роздратовано',
    'authority_assertion': 'наполегливо',
    'calm_reflective': 'спокійно',
    'fear_urgency': 'тривожно',
    'positive_affect': 'радісно',
    'sadness_regret': 'сумно',
    'social_intent': 'дружньо',
    'uncertainty_surprise': 'здивовано',
    'vocal_intensity_pitch': 'підвищеним тоном',
    'vocal_texture_delivery': 'виразно',
}
TAG = re.compile(r'<(ev|sty:stt|sty:end):([a-z_]+)>')
# A '<' that may still grow into a speaker/event/style tag in the next token.
PARTIAL_TAG = re.compile(r'<[a-z_:0-9]{0,40}')


def _label(kind, name, styles):
    if kind == 'ev':
        return EVENTS.get(name, name.replace('_', ' '))
    if kind == 'sty:stt' and styles and name != 'flat':
        return STYLES.get(name, name.replace('_', ' '))
    return None


def render(text, styles=False):
    """Replace event/style tokens with readable marks (or drop them)."""
    if not TAG.search(text):
        return text
    out, last = [], 0
    for match in TAG.finditer(text):
        out.append(text[last:match.start()])
        label = _label(match[1], match[2], styles)
        if label is not None:
            before = ''.join(out)
            if before and not before[-1].isspace():
                out.append(' ')
            out.append(f'[{label}]')
            following = text[match.end():match.end() + 1]
            if following and not following.isspace() and following not in ',.!?;:)':
                out.append(' ')
        last = match.end()
    out.append(text[last:])
    result = ''.join(out)
    # Dropped tags leave doubled spaces or a space before punctuation.
    result = re.sub(r'(?<=\S) {2,}(?=\S)', ' ', result)
    return re.sub(r'(?<=[\w\]]) +(?=[,.!?;:])', '', result)


def strip(text):
    """Remove every event/style token (for validation and speaker voting)."""
    return re.sub(r' {2,}', ' ', TAG.sub(' ', text))
