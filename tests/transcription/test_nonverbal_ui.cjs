const assert = require('node:assert/strict');
const page = require('node:fs').readFileSync(require('node:path').join(__dirname,'../../apps/omlx-web/omlx_web/templates/chat.html'),'utf8');
const start=page.indexOf('    loadTranslationPreferences()');
const end=page.indexOf('    // ===== Realtime microphone transcription =====',start);
const methods=Function('return ({'+page.slice(start,end)+'})')();
const storage=new Map();
global.localStorage={getItem:key=>storage.get(key),setItem:(key,value)=>storage.set(key,value)};
global.window={t:x=>x};
const make=(model='Nemotron-3.5-Transcribe-30B-A4B-MLX')=>({...methods,currentModel:model,
    currentChatId:'test',diarizeUpload:false,translateUpload:false,
    soundsUpload:false,stylesUpload:false,rawTagsUpload:false,targetLanguage:'Ukrainian',speechAudio:{},speechBusy:{},speechError:{},speechProgress:{},
    translationModel:'',translationContext:'',recognitionLanguage:'uk',
    streams:{test:{}},chats:{test:{messages:[]}},micActive:()=>false,
    resolveGatewayModelId:x=>x,getChatSession(){return this.chats.test;},getStreamSession(){return this.streams.test;},
    isCurrentChatStreaming(){return !!this.streams.test.isStreaming;},newMessageId:()=>crypto.randomUUID(),
    resetStreamSession(s){Object.assign(s,{isStreaming:false,streamingContent:'',statusLog:[]});},
    setEngineStatus(){},getApiKey:()=>'',scrollToBottom(){},forceScrollToBottom(){},saveCurrentChat(){},scheduleEnhanceMessages(){}});
async function send(app){
    let request;
    global.fetch=async(url,options)=>{
        request={url,form:options.body};
        return new Response('data: '+JSON.stringify({type:'transcript.text.done',text:'Так [сміх]',
            model_text:'Так <ev:laughter>',audio_id:'a'.repeat(32),
            annotations:[{text:'Так',marks:[{tag:'<ev:laughter>',word:1}],spans:[]}]})+'\n\n');
    };
    const file=new File(['fixture'],'test.wav',{type:'audio/wav'});
    app.uploadAudio=[{file,filename:file.name,size:file.size}];
    await app.sendTranscriptionMessage();
    return request;
}
const flags=form=>['sounds','styles','raw_tags'].map(name=>form.get(name));
(async()=>{
    // The old single option migrates to sounds + styles.
    storage.set('nemotron-nonverbal','true');
    let app=make();app.loadMarkPreferences();
    assert.deepEqual([app.soundsUpload,app.stylesUpload,app.rawTagsUpload],[true,true,false]);
    // Each option is remembered independently.
    app.soundsUpload=false;app.stylesUpload=true;app.rawTagsUpload=true;app.verifySpeech=false;app.saveMarkPreferences();
    const restored=make();restored.loadMarkPreferences();
    assert.deepEqual([restored.soundsUpload,restored.stylesUpload,restored.rawTagsUpload],[false,true,true]);
    assert.equal(restored.verifySpeech,false);
    // Nemotron uploads use the fork endpoint and carry the three flags.
    let request=await send(restored);
    assert.equal(request.url,'/v1/audio/transcriptions/diarize');
    assert.deepEqual(flags(request.form),['false','true','true']);
    assert.equal(request.form.has('nonverbal'),false);
    assert.equal(restored.chats.test.messages.at(-1).content,'Так [сміх]');
    const meta=restored.chats.test.messages.at(-1)._transcriptionMeta;
    assert.equal(meta.format,'omlx-nemotron-marks/1');assert.equal(meta.model_text,'Так <ev:laughter>');
    assert(page.includes('downloadTranscriptionMeta(msg)'));
    assert.equal(meta.audio_id,'a'.repeat(32));assert.equal(meta.stt_model,'Nemotron-3.5-Transcribe-30B-A4B-MLX');
    assert.equal(meta.language,'uk');
    // Speaking posts the kept recording id and metadata, then exposes a playable URL.
    const msg=restored.chats.test.messages.at(-1);let speech;
    const pcm=Buffer.from(new Int16Array([1,2,3,4]).buffer).toString('base64');
    global.fetch=async(url,options)=>{speech={url,body:JSON.parse(options.body)};
        const lines=[{type:'progress',message:'Озвучую частину 1 з 2'},{type:'audio',sample_rate:24000,pcm16:pcm},
            {type:'audio',sample_rate:24000,pcm16:pcm},{type:'done'}].map(x=>JSON.stringify(x)).join('\n')+'\n';
        return new Response(lines,{status:200,headers:{'Content-Type':'application/x-ndjson'}});};
    let made;global.URL.createObjectURL=blob=>{made=blob;return 'blob:speech';};
    await restored.speakTranscription(msg);
    assert.equal(speech.url,'/v1/audio/speech/transcription');assert.equal(speech.body.stream,true);
    assert.equal(speech.body.audio_id,'a'.repeat(32));assert.equal(speech.body.use_translation,false);
    assert.equal(restored.speechAudio[msg.id],'blob:speech');assert.equal(restored.speechBusy[msg.id],false);
    assert.equal(made.size,44+16,'both parts are joined into one WAV');
    global.fetch=async()=>new Response(JSON.stringify({type:'error',detail:'збій моделі'})+'\n',{status:200});
    await restored.speakTranscription(msg);
    assert.match(restored.speechError[msg.id],/збій моделі/);
    // The status/player block sits under the header that holds the button, above the message text.
    const assistant=page.indexOf('<!-- Assistant Message -->');
    const block=page.indexOf('<!-- Fork: spoken transcription');
    assert(block>assistant && block<page.indexOf('message-body markdown-content',assistant));
    // Stop aborts the request.
    let aborted=false;restored._speechSessions={[msg.id]:{controller:{abort(){aborted=true;}},player:null}};
    restored.stopSpeech(msg);assert(aborted);
    global.fetch=async()=>new Response(JSON.stringify({detail:'Запис вже видалено'}),{status:410});
    await restored.speakTranscription(msg);
    assert.match(restored.speechError[msg.id],/Запис вже видалено/);
    assert(page.includes('speakTranscription(msg)'));
    // The button binds a method: speechBusy[msg.id] in the template kept it disabled in real browsers.
    assert(page.includes(':disabled="isSpeechBusy(msg)"'));assert.equal(restored.isSpeechBusy(msg),false);
    restored.soundsUpload=true;restored.stylesUpload=false;restored.rawTagsUpload=false;
    request=await send(restored);assert.deepEqual(flags(request.form),['true','false','false']);
    // Other models keep the standard OpenAI endpoint and never send the flags.
    const whisper=make('whisper-large-v3');whisper.soundsUpload=whisper.stylesUpload=whisper.rawTagsUpload=true;
    request=await send(whisper);
    assert.equal(request.url,'/v1/audio/transcriptions');assert.equal(request.form.has('sounds'),false);
    for (const model of ['soundsUpload','stylesUpload','rawTagsUpload']) assert(page.includes('x-model="'+model+'"'));
    console.log('PASS: sounds, styles and raw-tag options persist separately, migrate the old option and reach uploads');
})().catch(error=>{console.error(error);process.exitCode=1;});
