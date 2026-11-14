const assert = require('node:assert/strict');
const page = require('node:fs').readFileSync(require('node:path').join(__dirname,'../../apps/omlx-web/omlx_web/templates/chat.html'),'utf8');
const start=page.indexOf('    loadTranslationPreferences()');
const end=page.indexOf('    // ===== Realtime microphone transcription =====',start);
const methods=Function('return ({'+page.slice(start,end)+'})')();
const storage=new Map();
global.localStorage={getItem:key=>storage.get(key),setItem:(key,value)=>storage.set(key,value)};
global.window={t:x=>x};
const make=(model='Nemotron-3.5-Transcribe-30B-A4B-MLX')=>({...methods,currentModel:model,
    currentChatId:'test',diarizeUpload:false,translateUpload:false,nonverbalUpload:false,targetLanguage:'Ukrainian',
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
        return new Response('data: '+JSON.stringify({type:'transcript.text.done',text:'Так [сміх]'})+'\n\n');
    };
    const file=new File(['fixture'],'test.wav',{type:'audio/wav'});
    app.uploadAudio={file,filename:file.name,size:file.size};
    await app.sendTranscriptionMessage();
    return request;
}
(async()=>{
    // The choice is remembered across sessions.
    const app=make();app.nonverbalUpload=true;app.saveNonverbalPreference();
    const restored=make();restored.loadNonverbalPreference();assert.equal(restored.nonverbalUpload,true);
    // Plain Nemotron upload uses the fork route so marks are rendered, and carries the flag.
    let request=await send(restored);
    assert.equal(request.url,'/v1/audio/transcriptions/diarize');
    assert.equal(request.form.get('nonverbal'),'true');
    assert.equal(request.form.get('diarize'),'false');assert.equal(request.form.get('translate'),'false');
    assert.equal(restored.chats.test.messages.at(-1).content,'Так [сміх]');
    restored.nonverbalUpload=false;restored.saveNonverbalPreference();
    request=await send(restored);assert.equal(request.form.get('nonverbal'),'false');
    // Other models keep the standard OpenAI endpoint and never send the flag.
    const whisper=make('whisper-large-v3');whisper.nonverbalUpload=true;
    request=await send(whisper);
    assert.equal(request.url,'/v1/audio/transcriptions');assert.equal(request.form.has('nonverbal'),false);
    assert(page.includes('x-model="nonverbalUpload"'));
    console.log('PASS: nonverbal option persists, routes Nemotron uploads through the fork endpoint and sends the flag');
})().catch(error=>{console.error(error);process.exitCode=1;});
