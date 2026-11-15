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
    soundsUpload:false,stylesUpload:false,rawTagsUpload:false,targetLanguage:'Ukrainian',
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
            model_text:'Так <ev:laughter>',annotations:[{text:'Так',marks:[{tag:'<ev:laughter>',word:1}],spans:[]}]})+'\n\n');
    };
    const file=new File(['fixture'],'test.wav',{type:'audio/wav'});
    app.uploadAudio={file,filename:file.name,size:file.size};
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
    app.soundsUpload=false;app.stylesUpload=true;app.rawTagsUpload=true;app.saveMarkPreferences();
    const restored=make();restored.loadMarkPreferences();
    assert.deepEqual([restored.soundsUpload,restored.stylesUpload,restored.rawTagsUpload],[false,true,true]);
    // Nemotron uploads use the fork endpoint and carry the three flags.
    let request=await send(restored);
    assert.equal(request.url,'/v1/audio/transcriptions/diarize');
    assert.deepEqual(flags(request.form),['false','true','true']);
    assert.equal(request.form.has('nonverbal'),false);
    assert.equal(restored.chats.test.messages.at(-1).content,'Так [сміх]');
    const meta=restored.chats.test.messages.at(-1)._transcriptionMeta;
    assert.equal(meta.format,'omlx-nemotron-marks/1');assert.equal(meta.model_text,'Так <ev:laughter>');
    assert(page.includes('downloadTranscriptionMeta(msg)'));
    restored.soundsUpload=true;restored.stylesUpload=false;restored.rawTagsUpload=false;
    request=await send(restored);assert.deepEqual(flags(request.form),['true','false','false']);
    // Other models keep the standard OpenAI endpoint and never send the flags.
    const whisper=make('whisper-large-v3');whisper.soundsUpload=whisper.stylesUpload=whisper.rawTagsUpload=true;
    request=await send(whisper);
    assert.equal(request.url,'/v1/audio/transcriptions');assert.equal(request.form.has('sounds'),false);
    for (const model of ['soundsUpload','stylesUpload','rawTagsUpload']) assert(page.includes('x-model="'+model+'"'));
    console.log('PASS: sounds, styles and raw-tag options persist separately, migrate the old option and reach uploads');
})().catch(error=>{console.error(error);process.exitCode=1;});
