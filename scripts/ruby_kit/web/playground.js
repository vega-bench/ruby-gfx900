'use strict';
// No browser storage. Each model has a separate conversation for the life of this login.
const chat = (() => {
 const chats = new Map();
 let current;
 function state(name) {
  if(!chats.has(name)) chats.set(name,{messages:[],draft:'',format:'Chat',note:''});
  return chats.get(name);
 }
 function stop() {
  if(!current) return;
  const c = current;
  c.controller.abort();
  if(c.ticket) cancel(c);
 }
 function cancel(c) {
  const ticket = c.ticket;
  c.ticket = null;
  api('stop',{ticket}).catch(e=>{
   if(e.status!==409 && session===c.session) notice('Could not confirm cancellation. Check Requests.');
  });
 }
 function reset() { stop(); current=null; chats.clear(); }
 function bubble(role,content) {
  const text = typeof content==='string'?content:content[0].text;
  return '<article class="turn '+role+'"><strong>'+(role==='user'?'You':'Ruby')+
   (typeof content==='string'?'':', with an image')+'</strong><div>'+esc(text)+'</div></article>';
 }
 function transcript(thread) {
  return thread.messages.map(m=>bubble(m.role,m.content)).join('');
 }
 function view(){
  const model = data.models.find(m=>m.id===selected && m.type==='chat')||data.models.find(m=>m.type==='chat');
  if(!model)return panel('Chat',empty('Add a chat model to use the Playground.'));
  selected = model.id;
  const thread = state(selected);
  return '<div class="talk">'+panel('Conversation','<div id="conversation" aria-label="Conversation history"><div id="history">'+transcript(thread)+'</div>'+
   '<div id="pending"></div><div id="incoming" hidden><strong>Ruby</strong><div id="reply" role="log"></div></div></div>'+
   '<p class="hello">Send a message to try '+esc(selected)+'.</p>'+
   '<p id="turnNote" role="status">'+esc(thread.note)+'</p>'+
   '<form id="play"><textarea name="prompt" rows="3" aria-label="Message" placeholder="Write a message" required>'+esc(thread.draft)+'</textarea>'+
   '<div class="actions"><label class="attach"><span>Image, up to 4 MiB</span><input name="image" type="file" accept="image/png,image/jpeg,image/webp"></label>'+
   '<div class="actions"><button type="button" data-act="stop" disabled>Stop</button><button class="primary">Send</button></div></div></form>',
   btn('new-chat','New chat'))+
   '<div class="side">'+panel('Setup','<div class="fields"><label>Model<select name="model" form="play" id="chatModel">'+modelOpts(selected,true)+'</select></label>'+
   '<label>Reply format<select name="format" form="play">'+opts(['Chat','JSON object','Tool call'].map(s=>[s,s]),thread.format)+'</select></label>'+
   '<small>Press Ctrl and Enter to send. Each model keeps its own chat until you disconnect or reload. Tool calls are shown, never run.</small></div>')+
   panel('Connect a client','<p>Run this on the machine your client uses.</p><pre>ruby client claude --url http://127.0.0.1:'+
   (Number.isInteger(data.inference_port)?data.inference_port:8080)+'</pre>')+'</div></div>';
 }
 function scroll(){
  const box=$('#conversation');
  if(box)box.scrollTop=box.scrollHeight;
 }
 function mount(){
  const form=$('#play'); if(!form)return;
  const name=selected, thread=state(name);
  form.elements.prompt.oninput=e=>{thread.draft=e.target.value};
  form.elements.prompt.onkeydown=e=>{
   if((e.ctrlKey||e.metaKey)&&e.key==='Enter'&&!e.isComposing){e.preventDefault();form.requestSubmit()}
  };
  form.elements.format.onchange=e=>{thread.format=e.target.value};
  form.elements.model.onchange=e=>{selected=e.target.value;redraw()};
  $('[data-act="new-chat"]').onclick=()=>{chats.delete(name);redraw();$('#play textarea').focus()};
  scroll();
 }
 function redraw(){v.innerHTML=view();mount()}
 async function play(form){
  if(current)return;
  const values=new FormData(form), name=values.get('model'), thread=state(name);
  const file=values.get('image'), prompt=values.get('prompt'), kind=values.get('format');
  if(!prompt.trim())throw Error('Write a message first.');
  thread.draft=prompt;thread.format=kind;
  const c={controller:new AbortController(),session,ticket:null};
  current=c;
  const alive=()=>current===c && !c.controller.signal.aborted && form.isConnected;
  const controls=[...form.elements,$('[data-act="new-chat"]')],stopButton=form.querySelector('[data-act="stop"]');
  for(const el of controls) el.disabled=el!==stopButton;
  const target=$('#reply'), info=$('#turnNote'), history=$('#history');
  target.textContent=''; $('#incoming').hidden=true; $('#pending').replaceChildren();
  history.innerHTML=transcript(thread);
  let completed=false;
  try{
   let content=prompt;
   if(file?.size){
    if(file.size>4194304||!['image/jpeg','image/png','image/webp'].includes(file.type))throw Error('Select a PNG, JPEG or WebP up to 4 MiB.');
    if(!data.models.find(m=>m.id===name)?.vision)throw Error('This profile has no vision projector.');
    const url=await new Promise((ok,fail)=>{const reader=new FileReader();reader.onload=()=>ok(reader.result);reader.onerror=()=>fail(Error('Image could not be read.'));reader.readAsDataURL(file)});
    content=[{type:'text',text:prompt},{type:'image_url',image_url:{url}}];
   }
   if(!alive())return;
   const user={role:'user',content};
   const request={model:name,messages:thread.messages.concat(user),max_tokens:1024,stream:true};
   if(kind==='JSON object')request.response_format={type:'json_object'};
   if(kind==='Tool call')request.tools=[{type:'function',function:{name:'lookup',description:'Look up a phrase',parameters:{type:'object',properties:{query:{type:'string'}},required:['query']}}}];
   if(request.messages.length>63 || new Blob([JSON.stringify(request)]).size>6*1024*1024-128)
    throw Error('Conversation limit reached. Start a new chat or use a smaller image.');
   $('#pending').innerHTML=bubble('user',content);
   $('#incoming').hidden=false;
   info.textContent='Waiting for Ruby…';scroll();
   const reservation=await api('turn',{});
   c.ticket=reservation.ticket;
   if(!alive()){if(session===c.session)cancel(c);return}
   const response=await api('play',{...request,ticket:c.ticket},c.controller.signal);
   const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
   let buffer='',finished=false,answer='',reasoning='',tool=false;
   const calls=[];
   while(!finished){
    const {value,done}=await reader.read();
    if(!alive())return;
    buffer+=value||'';
    const lines=buffer.split('\n');buffer=done?'':lines.pop();
    for(const line of lines){
     if(!line.startsWith('data:'))continue;
     const chunk=line.slice(5).trim();
     if(chunk==='[DONE]'){finished=true;break}
     const event=JSON.parse(chunk);
     if(event.error)throw Error(event.error.message||'Stream failed.');
     const delta=event.choices?.[0]?.delta;
     if(!delta)continue;
     if(delta.reasoning_content)reasoning+=delta.reasoning_content;
     if(delta.content)answer+=delta.content;
     for(const part of delta.tool_calls||[]){
      tool=true;
      const i=part.index??0;
      if(!Number.isInteger(i)||i<0||i>=64)throw Error('Invalid tool response.');
      const item=calls[i]??={name:'',arguments:''};
      item.name+=part.function?.name||'';item.arguments+=part.function?.arguments||'';
     }
     info.textContent='Receiving reply…';
     target.textContent=tool?JSON.stringify(calls,null,2):answer||reasoning;
     scroll();
    }
    if(done)break;
   }
   if(!finished)throw Error('The stream ended early.');
   if(!alive())return;
   completed=true;
   if(tool){
    thread.note='Tool preview only. Nothing was executed or added to the conversation.';
   }else if(answer){
    thread.messages.push(user,{role:'assistant',content:answer});
    thread.note='';thread.draft='';form.elements.prompt.value='';form.elements.image.value='';
   }else thread.note='No answer returned. The message was kept as a draft.';
   info.textContent=thread.note;
  }catch(err){
   if(form.isConnected && session===c.session){
    info.textContent=c.controller.signal.aborted?'Stopped. Message kept as a draft.':err.message;
   }
  }finally{
   if(!completed && c.ticket && session===c.session)cancel(c);
   if(current===c)current=null;
   if(form.isConnected){
    if(c.controller.signal.aborted)info.textContent='Stopped. Message kept as a draft.';
    for(const el of controls)el.disabled=el===stopButton;
    if(completed)form.elements.prompt.focus({preventScroll:true});
   }
  }
 }
 return {view,mount,play,reset,stop};
})();
