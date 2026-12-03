// Optional lip-sync: request scope, persisted preference, progressive result/failure.
const assert = require('node:assert/strict');
const page = require('node:fs').readFileSync(require('node:path').join(__dirname,
    '../../apps/omlx-web/omlx_web/templates/chat.html'), 'utf8');
const methods = Function('return ({' + page.slice(page.indexOf('    async dubTranscription(msg,'),
    page.indexOf('    _speechTick(msg) {')) + page.slice(page.indexOf('    loadMarkPreferences() {'),
    page.indexOf('    markOptions() {')) + '})')();
const app = () => ({...methods, dubLipsync: false, fillerPauses: true,
    speechBusy: {}, speechError: {}, speechProgress: {}, dubPreview: {}, dubLoading: {},
    isSpeechBusy: () => false, stopSpeech() {}, getApiKey: () => 'k', saved: 0,
    saveCurrentChat() { this.saved++; }});
const message = hasVideo => ({id: 'm', _transcriptionMeta: {audio_id: 'a'.repeat(32),
    stt_model: 'nemotron', has_video: hasVideo, annotations: []}});
let sent, sentUrl;
function response(events) {
    global.fetch = async (url, options) => {
        sentUrl = url;
        sent = JSON.parse(options.body);
        return new Response(events.map(x => JSON.stringify(x)).join('\n') + '\n');
    };
}
const ordinary = {type: 'dub', seconds: 1, audio_url: '/audio', video_url: '/video', stats: {}};
(async () => {
    const a = app();
    let m = message(true);
    response([ordinary, {type: 'done'}]);
    await a.dubTranscription(m);
    assert.equal(sent.lipsync, false, 'ordinary dubbing stays the default');
    a.dubLipsync = true;
    m = message(false);
    await a.dubTranscription(m);
    assert.equal(sent.lipsync, false, 'audio-only records never request lip-sync');
    m = message(true);
    response([ordinary, {type: 'dub', seconds: 1, audio_url: '/audio', video_url: '/synced',
        original_video_url: '/video', stats: {lipsync: {synced: 25}}}, {type: 'done'}]);
    await a.dubTranscription(m);
    assert.equal(sent.lipsync, true);
    assert.equal(m._transcriptionMeta.dub.video_url, '/synced');
    assert.equal(m._transcriptionMeta.dub.original_video_url, '/video');
    assert.equal(m._transcriptionMeta.dub.stats.lipsync.synced, 25);
    m = message(true);
    response([ordinary, {type: 'warning', message: 'Дубляж готовий, але синхронізація не завершилася'}, {type: 'done'}]);
    await a.dubTranscription(m);
    assert.equal(m._transcriptionMeta.dub.video_url, '/video');
    assert.match(a.speechError.m, /Дубляж готовий/);
    assert.equal(a.speechBusy.m, false);
    m._transcriptionMeta.dub.stats = {generated: 12, speech_spans: [[0.1, 0.8]]};
    response([{type: 'dub', seconds: 1, audio_url: '/audio', video_url: '/synced',
        stats: {lipsync: {synced: 20}}}, {type: 'done'}]);
    await a.dubTranscription(m, null, true);
    assert.equal(sentUrl, '/v1/audio/speech/transcription/lipsync');
    assert.deepEqual(sent.spans, [[0.1, 0.8]]);
    assert.equal(sent.mode, undefined, 'the retry does not request synthesis');
    assert.equal(m._transcriptionMeta.dub.stats.generated, 12, 'TTS metadata stays available');
    assert.equal(m._transcriptionMeta.dub.stats.lipsync.synced, 20);
    const store = new Map();
    global.localStorage = {getItem: key => store.get(key) || null, setItem: (key, value) => store.set(key, value)};
    a.saveMarkPreferences();
    const b = app(); b.loadMarkPreferences();
    assert.equal(b.dubLipsync, true);
    localStorage.setItem('nemotron-marks', '{}');
    b.loadMarkPreferences();
    assert.equal(b.dubLipsync, false, 'old preferences do not implicitly enable inference');
    assert(page.includes('x-model="dubLipsync"'));
    console.log('PASS: optional lip-sync, audio-only exclusion, separate results, failure fallback, preferences');
})().catch(e => { console.error(e); process.exitCode = 1; });
