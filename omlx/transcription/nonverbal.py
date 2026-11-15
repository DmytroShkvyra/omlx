# SPDX-License-Identifier: Apache-2.0
# Fork modification: readable Nemotron non-speech and speaking-style marks.
"""Nemotron special tokens for non-speech events and speaking style.

The checkpoint can emit <ev:*> event tokens (laughter, cough, breath, ...) and
<sty:stt:*> ... <sty:end:*> style spans. The rich prompt asks for them, but
they also appear spontaneously in plain ASR/SAA output. Because decoding keeps
special tokens (speaker tags are special tokens too), they reached the UI raw.

Display (independent options in the UI):
* events are always shown as short Ukrainian marks such as [сміх];
  the "Звуки" option additionally asks the model for them (EVENTS_PROMPT);
* style spans are dropped unless the "Манера мовлення" option is on: then the
  model is asked for them (STYLES_PROMPT) and a span start is shown, for
  example [спокійно]; span ends and the neutral style are dropped;
* "Сирі мітки" shows every event/style token exactly as emitted, as inline
  code so Markdown/HTML sanitising cannot swallow it.
Speaker tags are handled elsewhere (headings) in every mode.
"""
import re

NONVERBAL_PROMPT = (' Use <ev:*> and <sty:*> special tokens to recognize all non-speech '
                    'verbatims and speaking style.')
EVENTS_PROMPT = ' Use <ev:*> special tokens to recognize all non-speech verbatims.'
STYLES_PROMPT = ' Use <sty:*> special tokens to recognize speaking style.'


def request_prompt(sounds=False, styles=False):
    """Prompt suffix asking the model for event and/or style tokens."""
    if sounds and styles:
        return NONVERBAL_PROMPT  # the checkpoint's own rich-transcription wording
    return EVENTS_PROMPT if sounds else (STYLES_PROMPT if styles else '')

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
CODE = chr(96)  # Markdown inline-code delimiter
TAG = re.compile(r'<(ev|sty:stt|sty:end):([a-z_]+)>')
# A '<' that may still grow into a speaker/event/style tag in the next token.
PARTIAL_TAG = re.compile(r'<[a-z_:0-9]{0,40}')


def _label(kind, name, styles):
    if kind == 'ev':
        return EVENTS.get(name, name.replace('_', ' '))
    if kind == 'sty:stt' and styles and name != 'flat':
        return STYLES.get(name, name.replace('_', ' '))
    return None


def render(text, styles=False, raw=False):
    """Replace event/style tokens with readable marks (or drop them).

    raw=True keeps every token verbatim, wrapped as inline code."""
    if not TAG.search(text):
        return text
    out, last = [], 0
    for match in TAG.finditer(text):
        out.append(text[last:match.start()])
        label = _label(match[1], match[2], styles)
        if raw or label is not None:
            before = ''.join(out)
            if before and not before[-1].isspace():
                out.append(' ')
            out.append(CODE + match[0] + CODE if raw else f'[{label}]')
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



# ---------------------------------------------------------------------------
# Structured marks for TTS and for keeping marks across re-decodes
# ---------------------------------------------------------------------------
# Fork modification (#keep-marks): the model emits event/style tokens
# spontaneously, so a second decode of the same audio (a live preview decoded
# again, or the final whole-recording pass) often drops marks the first one
# had. merge() carries them over by word alignment, and annotate() turns the
# raw model text into per-turn metadata (clean text + mark positions) that a
# TTS front end can use to reproduce laughter, breaths or speaking style.

SPEAKER_TAG = re.compile(r'<spk:([0-7])>')
WORD = re.compile(r"[\w'’-]+")
_ANY_TAG = re.compile(r'<spk:[0-7]>|' + TAG.pattern)
KINDS = {'ev': 'event', 'sty:stt': 'style_start', 'sty:end': 'style_end'}


def _scan(text):
    """Words and marks in order: [('w', word, start, end) | ('m', tag, start, end)]."""
    items, last = [], 0
    for match in _ANY_TAG.finditer(text + '<spk:0>'):
        for word in WORD.finditer(text, last, min(match.start(), len(text))):
            items.append(('w', word[0].lower(), word.start(), word.end()))
        if match.start() < len(text) and not match[0].startswith('<spk:'):
            items.append(('m', match[0], match.start(), match.end()))
        last = match.end()
    return items


def _marks_by_word(items, text=''):
    """[(word_index, tag, after_punct)]: a mark precedes word word_index (== word
    count: at the end); after_punct is True when punctuation separates it from
    the previous word ("завтра. <ev:throat_cough>")."""
    out, count, prev_end = [], 0, None
    for kind, value, start, end in items:
        if kind == 'w':
            count += 1
            prev_end = end
        else:
            gap = text[prev_end:start] if prev_end is not None else ''
            out.append((count, value, bool(re.search(r'[^\s]', gap))))
    return out


def merge(base, donor):
    """Add marks the donor decode has and base lacks, at the aligned word positions.

    Both are raw model texts of overlapping audio. A donor mark is kept only
    if its neighbouring word is aligned in base and base has no identical mark
    within one word of that position."""
    if not donor or not TAG.search(donor):
        return base
    b_items, d_items = _scan(base), _scan(donor)
    b_words = [i for i in b_items if i[0] == 'w']
    d_words = [i[1] for i in d_items if i[0] == 'w']
    if not b_words or not d_words:
        return base
    import difflib
    matcher = difflib.SequenceMatcher(a=d_words, b=[w[1] for w in b_words], autojunk=False)
    mapping = {}
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            mapping[block.a + k] = block.b + k
    existing = {}
    for index, tag, _ in _marks_by_word(b_items, base):
        existing.setdefault(tag, []).append(index)
    inserts = []
    for index, tag, after_punct in _marks_by_word(d_items, donor):
        starts_span = tag.startswith('<sty:stt:')
        if index in mapping and (starts_span or index == 0 or index - 1 not in mapping):
            # Before the word it precedes (a style span starts at its first word).
            target = mapping[index]
            position, piece = b_words[target][2], tag + ' '
        elif index > 0 and index - 1 in mapping:
            # Right after the word it followed ("Так <ev:laughter>," / "завтра. <ev:throat_cough>").
            target = mapping[index - 1] + 1
            position = b_words[target - 1][3]
            if after_punct:
                position += len(re.match(r'[^\w\s<]*', base[position:])[0])
            piece = ' ' + tag
        else:
            continue
        if any(abs(target - j) <= 1 for j in existing.get(tag, ())):
            continue
        existing.setdefault(tag, []).append(target)
        inserts.append((position, piece))
    for position, piece in sorted(inserts, key=lambda item: item[0], reverse=True):
        base = base[:position] + piece + base[position:]
    return base


def annotate_turn(raw, approximate=False):
    """{'text': clean text, 'marks': [...], 'spans': [...]} for one turn of raw model text."""
    clean, marks, words = [], [], 0
    last = 0
    for match in TAG.finditer(raw):
        clean.append(raw[last:match.start()])
        last = match.end()
        prefix = re.sub(r'\s+', ' ', ''.join(clean)).lstrip()
        kind, name = match[1], match[2]
        mark = {'tag': match[0], 'kind': KINDS[kind], 'name': name,
                'label': EVENTS.get(name) if kind == 'ev' else STYLES.get(name),
                'word': len(WORD.findall(prefix)), 'char': len(prefix.rstrip()) if prefix.endswith(' ') else len(prefix)}
        if approximate:
            mark['approximate'] = True
        marks.append(mark)
    clean.append(raw[last:])
    text = re.sub(r'\s+', ' ', ''.join(clean)).strip()
    text = re.sub(r' (?=[,.!?;:])', '', text)
    total = len(WORD.findall(text))
    for mark in marks:
        mark['word'] = min(mark['word'], total)
        mark['char'] = min(mark['char'], len(text))
    spans, open_spans = [], {}
    for mark in marks:
        if mark['kind'] == 'style_start':
            open_spans[mark['name']] = mark['word']
        elif mark['kind'] == 'style_end' and mark['name'] in open_spans:
            spans.append({'style': mark['name'], 'label': STYLES.get(mark['name']),
                          'start_word': open_spans.pop(mark['name']), 'end_word': mark['word']})
    for name, start in open_spans.items():  # unclosed span runs to the end of the turn
        spans.append({'style': name, 'label': STYLES.get(name), 'start_word': start, 'end_word': total})
    return {'text': text, 'marks': marks, 'spans': spans}


def annotate(raw, diarize):
    """Per-turn annotations of raw model text (speaker tags split turns when diarize)."""
    if diarize:
        found = list(SPEAKER_TAG.finditer(raw))
        turns = [(int(m[1]), raw[m.end():found[i + 1].start() if i + 1 < len(found) else len(raw)])
                 for i, m in enumerate(found)]
    else:
        turns = [(None, raw)] if raw.strip() else []
    out = []
    for speaker, body in turns:
        item = annotate_turn(body)
        if speaker is not None:
            item = {'speaker': speaker, **item}
        out.append(item)
    return out


def insert_marks(text, marks, source_words):
    """Raw text: clean (translated) text with the marks at proportional word positions."""
    if not marks:
        return text
    words = list(WORD.finditer(text))
    inserts = []
    for mark in marks:
        # Round down: a mark that followed a word stays after its counterpart.
        index = int(mark['word'] / max(1, source_words) * len(words)) if source_words else 0
        index = min(len(words), max(0, index))
        if index < len(words):
            inserts.append((words[index].start(), mark['tag'] + ' '))
        else:
            inserts.append((len(text.rstrip()), ' ' + mark['tag']))
    for position, piece in sorted(inserts, key=lambda item: item[0], reverse=True):
        text = text[:position] + piece + text[position:]
    return text


def split_raw(raw, words):
    """Split raw model text after its words-th word (and the punctuation after it).

    A remainder continuing a speaker turn keeps that speaker tag."""
    count, cut = 0, None
    for item in _scan(raw):
        if item[0] == 'w':
            count += 1
            if count == words:
                cut = item[3]
                break
    if cut is None:
        return raw, ''
    tail = re.match(r'[^\w<]*', raw[cut:])
    cut += len(tail[0].rstrip())
    head, rest = raw[:cut], raw[cut:].strip()
    speakers = SPEAKER_TAG.findall(head)
    if speakers and rest and not rest.startswith('<spk:'):
        rest = f'<spk:{speakers[-1]}> ' + rest
    return head.rstrip(), rest



# ---------------------------------------------------------------------------
# Higgs Audio v3 TTS script (bosonai/higgs-tts-3-4b, see its PROMPTING.md)
# ---------------------------------------------------------------------------
# Sentence-level tags (emotion, style, speed/pitch/expressive prosody) go at
# the start of a sentence; sfx and pause tags go inline, and every sfx tag is
# followed, with no space, by a matching written sound. Marks without a Higgs
# counterpart (mouth or gesture noise, effort) are dropped.

HIGGS_INLINE = {
    'laughter': ('<|sfx:laughter|>', 'Ха-ха'),
    'throat_cough': ('<|sfx:cough|>', 'Кхе'),
    'crying': ('<|sfx:crying|>', 'Ох'),
    'music_vocal': ('<|sfx:humming|>', 'Мм'),
    'breath': ('<|prosody:pause|>', ''),
    'pause_timing': ('<|prosody:pause|>', ''),
}
HIGGS_SENTENCE_EVENTS = {'shout_exclaim': '<|style:shouting|>'}
HIGGS_STYLES = {
    'anger_contempt': '<|emotion:anger|>',
    'authority_assertion': '<|emotion:determination|>',
    'calm_reflective': '<|emotion:contemplation|>',
    'fear_urgency': '<|emotion:fear|>',
    'positive_affect': '<|emotion:enthusiasm|>',
    'sadness_regret': '<|emotion:sadness|>',
    'social_intent': '<|emotion:affection|>',
    'uncertainty_surprise': '<|emotion:surprise|>',
    'vocal_intensity_pitch': '<|prosody:expressive_high|>',
    'vocal_texture_delivery': '<|prosody:expressive_high|>',
    'flat': '<|prosody:expressive_low|>',
}
_SENTENCE = re.compile(r'[^.!?…]+(?:[.!?…]+["»”’)\]]*|$)\s*')
HIGGS_PAUSE = '<|prosody:pause|>'

# Hesitation sounds Nemotron writes verbatim ("е-е", "ем", "мм", "uh"). Spoken by
# a TTS model they sound like stumbling, so they are replaced with a pause.
# Real words ("ну", "да", "а", "так") are never touched.
FILLER = re.compile(r"(?<![\w'’-])(?:е+(?:-е+)*|е+-?м+|э+(?:-э+)*|э+-?м+|а+(?:-а+)+|а{2,}|м+|хм+|"
                    r"u+h+|u+m+|u+h+m+|e+r+m+|h+m+|m{2,})(?![\w'’-])", re.IGNORECASE)
_FILLER_TAIL = re.compile(r'(?:\s*(?:,|…|\.{2,}|—|–|-))*\s*')
_FILLER_LEAD = re.compile(r'(?:\s*(?:,|—|–))*\s*$')


def drop_fillers(text):
    """(text without hesitation sounds, old→new char map, new char positions for pauses).

    "Так, е, ну" → "Так, ну" with a pause before "ну"; a filler that opens a
    sentence is simply removed ("Е, ну, пост." → "Ну, пост."), and one that ends
    it takes the comma before it along ("Так, е." → "Так.")."""
    cuts = []  # (start, end, replacement, pause)
    for match in FILLER.finditer(text):
        start, end = match.start(), match.end()
        if cuts and start < cuts[-1][1]:
            continue
        if match.group()[0] in 'мМ' and re.search(r'\d\s*$', text[:start]):
            continue  # "5 м" is metres
        end += _FILLER_TAIL.match(text, end).end() - end
        before = text[:start].rstrip()
        after = text[end:end + 1]
        if after == '' or after in '.!?':
            lead = _FILLER_LEAD.search(text, cuts[-1][1] if cuts else 0, start)
            start = max(lead.start(), cuts[-1][1] if cuts else 0)
            kept = text[:start].rstrip()
            ending = '' if after or not kept or kept[-1] in '.!?…' else '.'
            if after and (not kept or kept[-1] in '.!?…'):
                end += 1  # a sentence of its own ("Так. Хм. Добре."): drop its full stop too
            cuts.append((start, end, ending, False))
        elif not before or before[-1] in '.!?…':
            # The sentence start already pauses; keep it capitalised.
            capital = text[end].upper() if match.group()[0].isupper() else text[end]
            cuts.append((start, end + 1, capital, False))
        else:
            cuts.append((start, end, '', True))
    if not cuts:
        return text, list(range(len(text) + 1)), []
    pieces, mapping, pauses, cursor = [], [], [], 0
    length = 0
    for start, end, replacement, pause in cuts:
        pieces.append(text[cursor:start])
        mapping.extend(range(length, length + start - cursor))
        length += start - cursor
        if pause:
            pauses.append(length)
        mapping.extend([length] * (end - start))
        pieces.append(replacement)
        length += len(replacement)
        cursor = end
    pieces.append(text[cursor:])
    mapping.extend(range(length, length + len(text) - cursor + 1))
    return ''.join(pieces), mapping, pauses


def higgs_turn(turn, fillers='pause'):
    """Higgs v3 input text for one annotated turn ({'text', 'marks', 'spans'}).

    fillers: 'pause' replaces hesitation sounds with a pause, 'drop' removes
    them, 'keep' leaves the text as recognised."""
    text, marks = turn['text'], turn.get('marks', [])
    word_starts = [m.start() for m in WORD.finditer(text)]

    def char_of(word):
        return word_starts[word] if word < len(word_starts) else len(text)

    span_chars = [(span['style'], char_of(span['start_word']), char_of(span['end_word']))
                  for span in turn.get('spans', [])]
    pauses = []
    if fillers in ('pause', 'drop'):
        text, mapping, pauses = drop_fillers(text)
        if fillers == 'drop':
            pauses = []

        def remap(char):
            return mapping[min(max(char, 0), len(mapping) - 1)]
        span_chars = [(style, remap(start), remap(end)) for style, start, end in span_chars]
        marks = [{**mark, 'char': remap(mark['char'])} if 'char' in mark else mark for mark in marks]
    sentences = [(m.start(), m.end()) for m in _SENTENCE.finditer(text) if m.group().strip()]
    if not sentences:
        return ''

    leading = [set() for _ in sentences]
    inline = []
    for position in pauses:
        if 0 < position < len(text.rstrip()):
            inline.append((position, HIGGS_PAUSE, ''))
    sounded = set()
    for style, start, end in span_chars:
        tag = HIGGS_STYLES.get(style)
        for index, (s0, s1) in enumerate(sentences):
            if tag and s0 < max(end, start + 1) and s1 > start:
                leading[index].add(tag)
    for mark in marks:
        if mark['kind'] != 'event':
            continue
        position = min(mark['char'], len(text))
        if mark['name'] in HIGGS_SENTENCE_EVENTS:
            index = max(0, sum(1 for s0, _ in sentences if s0 <= position) - 1)
            leading[index].add(HIGGS_SENTENCE_EVENTS[mark['name']])
        elif mark['name'] in HIGGS_INLINE:
            # After the punctuation that follows the word ("Так, <|sfx:laughter|>Ха-ха, звісно").
            position += len(re.match(r'[^\w\s]*', text[position:])[0])
            tag, sound = HIGGS_INLINE[mark['name']]
            if not sound and (position == 0 or position >= len(text.rstrip())):
                continue  # a pause at the very start or end of a turn does nothing
            inline.append((position, tag, sound))
            if sound:
                sounded.add(position)
    # A laugh or a cough where a filler was is already a break: no extra pause.
    inline = [item for item in inline if item[2] or item[0] not in sounded]
    pieces = []
    for index, (s0, s1) in enumerate(sentences):
        # Fixed order: emotion first, then style, then prosody.
        order = {'emotion': 0, 'style': 1, 'prosody': 2}
        tags = sorted(leading[index], key=lambda t: (order[t[2:].split(':')[0]], t))
        body, cursor = [], s0
        previous = None
        for position, tag, sound in sorted(set(item for item in inline if s0 <= item[0] < s1 or
                                               (index == len(sentences) - 1 and item[0] >= s1))):
            if not sound and previous == (position, tag):
                continue  # two pauses in one place (a filler next to a pause mark)
            previous = (position, tag)
            body.append(text[cursor:position])
            if sound:
                body.append(f' {tag}{sound}, ' if position < len(text.rstrip()) else f' {tag}{sound}.')
            else:
                body.append(f' {tag} ')
            cursor = position
        body.append(text[cursor:s1])
        pieces.append(''.join(tags) + re.sub(r'\s{2,}', ' ', ''.join(body)).strip())
    return ' '.join(pieces)


def higgs_script(annotations, fillers='pause'):
    """[{'speaker': id or None, 'text': Higgs v3 input}] per annotated turn."""
    return [{'speaker': turn.get('speaker'), 'text': higgs_turn(turn, fillers)} for turn in annotations
            if turn.get('text', '').strip()]
