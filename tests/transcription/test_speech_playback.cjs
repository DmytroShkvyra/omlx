// Live playback of spoken transcriptions: the session outlives synthesis, waits for
// late parts without gaps, and notices when the browser pauses the audio.
const assert = require('node:assert/strict');
const page = require('node:fs').readFileSync(require('node:path').join(__dirname,'../../apps/omlx-web/omlx_web/templates/chat.html'),'utf8');
const start=page.indexOf('    recordingForMessage(msg, index) {');
const end=page.indexOf('    _wavBlob(parts, rate) {',start);
const methods=Function('return ({'+page.slice(start,end)+page.slice(end,page.indexOf('    downloadTranscriptionMeta(msg) {'))+'})')();
let ctx, starts=[];
class FakeContext {
    constructor(){ this.currentTime=0; this.state='running'; this.destination={}; ctx=this; }
    resume(){ if (this.state!=='closed' && !this.stuck) this.state='running'; return Promise.resolve(); }
    suspend(){ this.state='suspended'; return Promise.resolve(); }
    close(){ this.state='closed'; }
    createBuffer(ch,len,rate){ return { duration: len/rate, getChannelData: () => new Float32Array(len) }; }
    createBufferSource(){ return { connect(){}, start(t){ starts.push(t); } }; }
}
global.window={AudioContext:FakeContext};
global.URL.createObjectURL=()=>'blob:speech';
const app={...methods,speechAudio:{},speechBusy:{},speechError:{},speechProgress:{},speechPlayback:{},fillerPauses:true,getApiKey:()=>''};
const msg={id:'m1',_transcriptionMeta:{audio_id:'a'.repeat(32),stt_model:'n',language:'en',translation_annotations:[]}};
const part=seconds=>JSON.stringify({type:'audio',sample_rate:1000,
    pcm16:Buffer.from(new Int16Array(seconds*1000).buffer).toString('base64')})+'\n';
const tick=()=>new Promise(r=>setTimeout(r,5));
const first=(async()=>{
    let push;
    const body=new ReadableStream({start(c){push=c;}});
    global.fetch=async(_url,options)=>{
        assert.equal(JSON.parse(options.body).verify_speech,true);
        return new Response(body,{status:200});
    };
    const running=app.speakTranscription(msg);
    push.enqueue(new TextEncoder().encode(part(1))); await tick();
    assert.deepEqual(starts,[0.1]);
    // Synthesis lags: the clock is held before the queue runs dry.
    ctx.currentTime=0.9; app._speechTick(msg);
    assert.equal(ctx.state,'suspended'); assert.equal(app.speechPlayback.m1.state,'buffering');
    push.enqueue(new TextEncoder().encode(part(1))); await tick();
    assert.equal(starts[1],1.1,'the next part follows without a gap');
    assert.equal(ctx.state,'suspended','still waiting for a few seconds of audio');
    push.enqueue(new TextEncoder().encode(part(2))); await tick();
    assert.equal(ctx.state,'running'); assert.equal(app.speechPlayback.m1.state,'playing');
    // Synthesis finishes long before playback: the session (and its context) stays alive.
    push.enqueue(new TextEncoder().encode(JSON.stringify({type:'done'})+'\n')); push.close();
    await running;
    assert.equal(app.speechBusy.m1,false); assert.equal(app.speechAudio.m1,'blob:speech');
    assert(app._speechSessions.m1,'playback continues after synthesis'); assert.equal(ctx.state,'running');
    // The browser pauses the audio by itself and refuses to resume without a click.
    ctx.state='interrupted'; ctx.stuck=true; app._speechTick(msg);
    assert.equal(app.speechPlayback.m1.state,'blocked');
    ctx.stuck=false; app.resumeSpeech(msg); assert.equal(ctx.state,'running');
    app.pauseSpeech(msg); assert.equal(app.speechPlayback.m1.state,'paused'); assert.equal(ctx.state,'suspended');
    app._speechTick(msg); assert.equal(ctx.state,'suspended','a user pause is not undone');
    app.resumeSpeech(msg);
    assert.equal(app.speechPlayback.m1.position,0.8);
    ctx.currentTime=4.1; app._speechTick(msg);
    assert.equal(app._speechSessions.m1,undefined,'the session ends after the last part');
    assert.equal(ctx.state,'closed'); assert.equal(app.speechPlayback.m1,undefined);
    // Playing the full recording stops the live playback.
    assert(page.includes('@play="stopSpeech(recording)"'));
    assert.equal(app.speechClock(125.7),'2:05');
    console.log('PASS: live speech playback outlives synthesis, holds for late parts, detects browser pauses');
})().catch(error=>{console.error(error);process.exitCode=1;});


// Dubbing: posts mode 'dub', keeps the result with the message, fetches files with the key.
first.then(async()=>{
    const app2={...methods,speechAudio:{},speechBusy:{},speechError:{},speechProgress:{},speechPlayback:{},dubPreview:{},dubLoading:{},
        fillerPauses:true,speechModel:'OmniVoice-bfloat16',verifySpeech:false,getApiKey:()=>'k',saved:0,saveCurrentChat(){this.saved++;}};
    const msg2={id:'m2',_transcriptionMeta:{audio_id:'b'.repeat(32),stt_model:'n',language:'en',translation_annotations:[]}};
    let sent;
    global.fetch=async(url,options)=>{sent={url,body:JSON.parse(options.body)};
        return new Response([{type:'progress',message:'Озвучую репліку 1 з 2'},
            {type:'dub',seconds:61.5,audio_url:'/a',video_url:'/v',video_name:'x.dub.mp4',stats:{}},{type:'done'}]
            .map(x=>JSON.stringify(x)).join('\n')+'\n',{status:200});};
    await app2.dubTranscription(msg2);
    assert.equal(sent.body.mode,'dub'); assert.equal(sent.body.use_translation,true);
    assert.equal(sent.body.tts_model,'OmniVoice-bfloat16');
    assert.equal(sent.body.verify_speech,false);
    assert.equal(msg2._transcriptionMeta.dub.video_url,'/v'); assert.equal(app2.saved,1);
    assert.equal(app2.speechBusy.m2,false); assert.equal(app2.speechError.m2,'');
    let headers, requested;
    const mediaUrl='/v1/audio/transcription-media/'+'b'.repeat(32)+'/video?token=scoped';
    global.fetch=async(url,options)=>{requested={url,options};headers=options.headers;
        return new Response(JSON.stringify({url:mediaUrl,filename:'dub-video.mp4',bytes:3*1024**3}),{status:200});};
    global.URL.createObjectURL=()=>{throw new Error('large dubs must not be buffered into a Blob');};
    await app2.openDub(msg2,'video',false);
    assert.equal(headers.Authorization,'Bearer k'); assert.deepEqual(app2.dubPreview.m2,{kind:'video',url:mediaUrl});
    assert.equal(requested.url,'/v/access'); assert.equal(requested.options.method,'POST');
    assert.equal(JSON.parse(requested.options.body).download,false);
    let clicked;
    global.document={createElement:()=>({click(){clicked=this;},remove(){}}),body:{appendChild(){}}};
    await app2.openDub(msg2,'video',true);
    assert.equal(clicked.href,mediaUrl); assert.equal(clicked.download,'dub-video.mp4');
    assert.equal(JSON.parse(requested.options.body).download,true);
    const transcript={id:'m3', _transcription:true, _transcriptionMeta:{audio_id:'c'.repeat(32)}};
    const oldSummary={id:'m4',role:'assistant',content:'### Постобробка транскрипції\n\nРезюме'};
    const summary={id:'m5',_postprocessFor:transcript.id};
    app2.messages=[transcript,oldSummary,summary];
    app2.currentChatId='chat';
    app2.getChatSession=()=>({messages:app2.messages});
    assert.equal(app2.recordingForMessage(oldSummary,1),transcript);
    assert.equal(app2.recordingForMessage(summary,2),transcript);
    const root='/v1/audio/speech/transcription/dub/'+transcript._transcriptionMeta.audio_id;
    global.fetch=async(url,options)=>{
        assert.equal(options.headers.Authorization,'Bearer k');
        if (url===root) return Response.json({dub:{video_url:root+'/video', audio_url:root+'/audio', seconds:5}});
        assert.equal(url,root+'/audio/access');
        return Response.json({url:'/v1/audio/transcription-media/'+transcript._transcriptionMeta.audio_id+'/audio?token=scoped'});
    };
    await app2.restoreKeptDub(transcript);
    assert.equal(app2.recordingForMessage(oldSummary,1)._transcriptionMeta.dub.video_url,root+'/video');
    await app2.openDub(transcript,'audio',false,oldSummary.id);
    assert.equal(app2.dubPreview[oldSummary.id].kind,'audio');
    assert.equal(app2.dubPreview[transcript.id],undefined);
    assert(page.includes('controls preload="metadata"'));
    assert(page.includes('@click="dubTranscription(msg)"'));
    assert(page.includes('x-model="dubAuto"'));
    console.log('PASS: dubbing request, result kept with the message, files fetched with the API key');
}).catch(error=>{console.error(error);process.exitCode=1;});

