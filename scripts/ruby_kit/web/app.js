'use strict';
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (n, digits=0) => Number.isFinite(n) ? n.toLocaleString('en-US',{maximumFractionDigits:digits}) : '—';
const icons = {
 Overview:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
 Models:'M12 3 2 8l10 5 10-5zM2 12l10 5 10-5M2 16l10 5 10-5',
 Requests:'M3 6h12M3 12h9M3 18h12M16 9l4 3-4 3',
 Performance:'M2 13h5l3-9 4 16 3-10 2 3h3',
 Playground:'M3 5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2H9l-6 4zM7 9h10M7 13h6',
 Settings:'M3 7h4m4 0h10M3 17h10m4 0h4M9 4a3 3 0 1 1 0 6 3 3 0 1 1 0-6m6 10a3 3 0 1 1 0 6 3 3 0 1 1 0-6',
 Diagnostics:'M4 4h16v16H4zM8 9l3 3-3 3m6 0h3',
 refresh:'M20 10A8 8 0 1 0 19 16M20 4v6h-6',
 gpu:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3m-6 14v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3'
};
const svg = k => '<svg class="icon" width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+icons[k]+'"/></svg>';
const pages=Object.keys(icons).slice(0,7);
$('nav').innerHTML=pages.map(p=>'<a href="#'+p+'">'+svg(p)+p+'</a>').join('');
$('#refresh').innerHTML=svg('refresh');
const tag = s => '<span class="tag"><i class="dot '+esc(s)+'"></i>'+esc(s)+'</span>';
const opts = (items, value) => items.map(([k,v])=>'<option value="'+esc(k)+'"'+(k===value?' selected':'')+'>'+esc(v)+'</option>').join('');
const modelOpts = (value,chat=false) => opts(data.models.filter(m=>!chat||m.type==='chat').map(m=>[m.id,m.id]),value);
const panel = (title, content, side='') => '<section class="panel"><div class="head"><h2>'+title+'</h2>'+side+'</div>'+content+'</section>';
const empty = text => '<p class="empty">'+esc(text)+'</p>';
const table = (labels,rows) => '<div class="scroll"><table><thead><tr>'+labels.map(s=>'<th scope="col">'+s+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(s=>'<td>'+s+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const btn = (action,name,value='')=>'<button type="button" data-act="'+action+'" data-id="'+esc(value)+'">'+name+'</button>';
const metric = (label,n,unit='')=>'<div class="metric"><span>'+label+'</span><b>'+esc(n)+' <i>'+unit+'</i></b></div>';
const v= $('#view');
let auth={},data,selected,active,session=0,loading=false,confirmAction,inspection='';
const notice = t=>$('#notice').textContent=t;
const page = ()=>pages.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'Overview';
async function api(path, body, signal) {
 const r=await fetch('/ruby/v1/'+path,{method:body?'POST':'GET',headers:{...auth,'Content-Type':'application/json'},body:body?JSON.stringify(body):undefined,signal,redirect:'error'});
 if(!r.ok) {
   let info;try{info=await r.json()}catch{}
   const error=new Error(info?.error?.message || 'Request failed (HTTP '+r.status+').');
   error.status=r.status;throw error;
 }
 return path==='play'?r:r.json();
}
async function refresh(force=false){
 if(!auth.Authorization||loading||document.hidden&&!force)return;
 const stamp=session;
 loading=true;
 try{
  const next=await api('overview',null,AbortSignal.timeout(12000));
  if(stamp!==session)return;
  if(auth['X-Ruby-Model-Admin-Key']&&!next.admin)throw new Error('Check the model admin key and enable model administration on the router.');
  data=next;
  $('#connect').hidden=true;$('#shell').hidden=false;
  $('#version').textContent='Ruby '+data.version;
  $('#status').innerHTML=tag(data.source==='simulation'?'simulation':'live');
  if(!data.models.some(m=>m.id===selected))selected=(data.models.find(m=>m.state==='ready')||data.models[0])?.id;
  render(force);
 }catch(e){
  if(stamp!==session)return;
  if(!data){$('#error').textContent=e.message;auth={};$('#login input').focus();}
  else if(e.status===401){logout();$('#error').textContent=e.message;}
  else{$('#status').innerHTML=tag('offline')+' Last reading '+new Date(data.observed_at*1000).toLocaleTimeString();}
 }finally{loading=false}
}
function logout(){
 traces.clear();pointer=null;
 chat.reset();profiles.reset();installReset();filters={model:'',state:'',id:''};session++;auth={};inspection='';data=selected=active=confirmAction=null;
 $('dialog').close();v.replaceChildren();notice('');$('#shell').hidden=true;$('#connect').hidden=false;
 $('#login').reset();$('#error').textContent='';$('#login input').focus();
}
$('#login').onsubmit=async e=>{
 e.preventDefault();
 const form=new FormData(e.target);
 auth={Authorization:'Bearer '+form.get('key')};
 if(form.get('admin'))auth['X-Ruby-Model-Admin-Key']=form.get('admin');
 e.target.reset();$('#error').textContent='';await refresh(true);
};
window.addEventListener('hashchange',()=>{if(data)render(true)});
document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh()});
setInterval(()=>refresh(),2000);

// One rate over time. The labels are HTML, so the drawing can stretch to any width. No inline styles: the page's policy refuses them.
const traces=new Map();
function graph(samples,kind,name){
 const rows=(samples||[]).slice(-60);
 while(rows.length&&rows[0][kind]==null)rows.shift();
 const seen=rows.filter(p=>p[kind]!=null);
 if(seen.length<2)return empty('Waiting for two consecutive readings.');
 const max=Math.max(4,Math.ceil(Math.max(...seen.map(p=>p[kind]))/20)*20), start=rows[0][0], span=Math.max(.01,rows.at(-1)[0]-start);
 const points=rows.map(p=>p[kind]==null?null:[600*(p[0]-start)/span,100-100*p[kind]/max,p[kind],rows.at(-1)[0]-p[0]]);
 let paths='',run=[];
 for(const p of [...points,null]){
  if(p){run.push(p);continue}
  if(run.length){
   const d='M'+run.map(q=>q[0].toFixed(1)+' '+q[1].toFixed(1)).join('L');
   paths+='<path class="area" d="'+d+'V100H'+run[0][0].toFixed(1)+'Z"/><path class="line" d="'+d+'"/>';
  }
  run=[];
 }
 traces.set(name,points.filter(Boolean));
 const secs=Math.round(span), label=kind===1?'Generation':'Prompt reading';
 return '<figure class="plot '+name+'"><div class="ticks" aria-hidden="true"><span>'+fmt(max)+'</span><span>'+fmt(max/2)+'</span><span>0</span></div>'+
  '<svg class="chart" data-trace="'+name+'" role="img" aria-label="'+label+' in tokens per second over '+secs+' seconds, highest '+fmt(Math.max(...seen.map(p=>p[kind])),1)+'" viewBox="0 0 600 100" preserveAspectRatio="none">'+
  '<path class="rule" d="M0 0H600M0 50H600M0 100H600"/>'+paths+'<line class="cursor" y1="0" y2="100" visibility="hidden"/></svg>'+
  '<figcaption><span>'+secs+' s ago</span><output></output><span>Now</span></figcaption></figure>';
}
let pointer=null;
function readout(){
 for(const svg of document.querySelectorAll('.chart')){
  const line=svg.querySelector('.cursor'),out=svg.parentNode.querySelector('output'),points=traces.get(svg.dataset.trace)||[];
  if(!pointer||pointer.name!==svg.dataset.trace||!points.length){line.setAttribute('visibility','hidden');out.textContent='';continue}
  const p=points.reduce((a,b)=>Math.abs(b[0]-pointer.x)<Math.abs(a[0]-pointer.x)?b:a);
  line.setAttribute('x1',p[0]);line.setAttribute('x2',p[0]);line.setAttribute('visibility','visible');
  out.textContent=fmt(p[2],1)+' tok/s, '+fmt(p[3])+' s ago';
 }
}
document.addEventListener('pointermove',e=>{
 const svg=e.target.closest?.('.chart'), before=pointer;
 if(svg){const box=svg.getBoundingClientRect();pointer={name:svg.dataset.trace,x:600*(e.clientX-box.left)/box.width}}else pointer=null;
 if(before||pointer)readout();
});
function hardware(){
 return '<div class="cards">'+(data.cards.map(c=>{
  const s=c.sensor||{},measured=s.vram_used!=null&&s.vram_total>0;
  const used=measured?s.vram_used/2**30:c.reserved_gb*1e9/2**30;
  const cap=(measured?s.vram_total:c.capacity_bytes)/2**30;
  return '<section class="panel gpu"><div class="row"><h2>GPU '+fmt(c.index)+'</h2><small>'+esc(c.label)+'</small></div>'+
   '<svg class="bar" viewBox="0 0 100 6" preserveAspectRatio="none" aria-hidden="true"><rect width="'+(cap>0?Math.min(100,100*used/cap):0).toFixed(1)+'" height="6"/></svg>'+
   '<dl><div><dt>'+(measured?'Memory used':'Memory reserved (estimate)')+'</dt><dd>'+fmt(used,1)+' of '+fmt(cap,1)+' GiB</dd></div>'+
   '<div><dt>Busy</dt><dd>'+fmt(s.busy_percent)+(s.busy_percent==null?'':'%')+'</dd></div>'+
   '<div><dt>Temperature</dt><dd>'+fmt(s.edge_c)+(s.edge_c==null?'':' °C')+'</dd></div></dl></section>';
 }).join('')||empty('No hardware data.'))+'</div>';
}
function speed(m){
 return panel('Speed now','<div class="speeds"><div class="main">'+metric('Generation',fmt(m.decode_tps,1),'tok/s')+graph(m.history,1,'decode')+'</div>'+
  '<div>'+metric('Prompt reading',fmt(m.prefill_tps,1),'tok/s')+graph(m.history,2,'prefill')+'</div></div>',
  '<div class="actions"><small>'+fmt(m.inflight)+' in progress</small><select id="model" aria-label="Model shown">'+modelOpts(m.id)+'</select></div>');
}
function modelTable(full){
 return '<div class="models">'+panel(full?'Model library':'Models',table(['Model','Quant','State','Cards','Context','Slots',full?'Manage':'Generation'],data.models.map(m=>[
  esc(m.id),esc(m.quant||'—'),tag(m.state),m.cards.length?m.cards.map(n=>'GPU '+fmt(n)).join(', '):'—',fmt(m.ctx),fmt(m.slots),
  full?(m.type==='chat'?btn('configure','Plan',m.id):'')+(data.admin?' '+btn('files','Files',m.id):'')+(data.admin&&m.type==='chat'&&m.state==='ready'&&(!data.ops.selected||data.ops.selected===m.id)&&data.models.some(x=>x.type==='chat'&&x.id!==m.id)? ' '+btn('switch','Switch',m.id):''):(m.decode_tps==null?'—':fmt(m.decode_tps,1)+' tok/s')
 ])),full?'':'<a href="#Models">Manage models</a>')+'</div>';
}
let filters={model:'',state:'',id:''};
function requests(){
 const ops=data.ops;
 if(!ops)return panel('Request controls',empty('Connect with the model admin key to see individual requests. Aggregate activity is shown in Overview.'));
 const matches=q=>(!filters.model||q.model===filters.model)&&(!filters.state||q.state===filters.state)&&q.id.startsWith(filters.id.toLowerCase());
 const recent=ops.recent.filter(matches);
 const controls='<div class="fields filters"><label>Model<select id="filterModel">'+opts([['','All models'],...data.models.map(m=>[m.id,m.id])],filters.model)+'</select></label>'+
  '<label>State<select id="filterState">'+opts([['','All states'],...['running','queued','responding','cancelling','cancelled','finished'].map(s=>[s,s])],filters.state)+'</select></label>'+
  '<label>Request ID<input id="filterId" placeholder="Starts with…" maxlength="32" value="'+esc(filters.id)+'"></label></div>';
 const rows=ops.requests.filter(matches).map(q=>[esc(q.id.slice(0,8)),esc(q.model),tag(q.state),fmt(q.age_s,1)+'s',fmt(q.queue_ms)+' ms',
 (q.state==='queued'&&ops.queue_enabled&&!q.priority?btn('promote','Prioritise',q.id)+' ':'')+btn('cancel','Cancel',q.id)]);
 return controls+'<div class="stack" id="requestRows">'+panel('Current requests',rows.length?table(['ID','Model','State','Age','Queued','Action'],rows):empty('No requests in progress.'),
 '<small>'+fmt(ops.requests_total)+' total</small>')+panel('Recent requests',recent.length?
 table(['ID','Model','State','Queue','First byte','First token','Prompt','Decode','Reused','Draft accepted'],recent.slice(-24).reverse().map(q=>{
  const t=q.timings||{},d=t.draft?.mtp||{};
  return [esc(q.id.slice(0,8)),esc(q.model),tag(q.state),fmt(q.queue_ms)+' ms',fmt(q.first_byte_ms)+' ms',fmt(q.first_token_ms)+' ms',fmt(t.prompt_ms)+' ms',fmt(t.predicted_ms)+' ms',fmt(t.cache_n),d.drafted?fmt(100*d.accepted/d.drafted,1)+'%':'—'];
 })):empty('No matching completed requests.'))+'</div>';
}
function updateRequests(){
 const box=$('#requestRows');
 if(!box)return;
 const fresh=document.createElement('template');
 fresh.innerHTML=requests();
 const content=fresh.content.querySelector('#requestRows');
 if(content)box.replaceChildren(...content.childNodes);
}
document.addEventListener('input',e=>{
 if(!e.target.closest('.filters'))return;
 filters={model:$('#filterModel').value,state:$('#filterState').value,id:$('#filterId').value.trim()};
 updateRequests();
});
function performance(m){
 const samples=(data.ops?.recent||[]).filter(q=>q.model===m.id&&q.generation===data.ops.generations[m.id]&&q.state==='finished');
 const drafts=samples.map(q=>q.timings?.draft?.mtp).filter(d=>d?.drafted>0&&Number.isFinite(d.accepted));
 const drafted=drafts.reduce((a,d)=>a+d.drafted,0);
 const accepted=drafts.reduce((a,d)=>a+d.accepted,0);
 const detail=drafted?'<p>Draft acceptance <strong>'+fmt(100*accepted/drafted,1)+'%</strong>, '+fmt(accepted)+' of '+fmt(drafted)+' draft tokens across '+fmt(drafts.length)+' recent replies.</p>':'';
 return speed(m)+panel('Cache and drafting','<div class="metrics">'+metric('Tokens read',fmt(m.read))+metric('Tokens reused',fmt(m.reused))+metric('Requested depth',fmt(m.requested_mtp))+metric('Reported depth',fmt(m.mtp))+'</div>'+detail+'<p>Counts cover the current backend lifetime. A dash means the server has no reading.</p>'+m.advice.map(a=>'<p>'+esc(a)+'</p>').join(''));
}
const shape=s=>fmt(s.ctx)+' tokens a chat, '+(s.slots===1?'one chat at a time':fmt(s.slots)+' chats at once');
let fitNumber=0;
function invalidatePlan(){
 fitNumber++;profiles.reset();
 $('#result').replaceChildren();
 $('#profile').replaceChildren();
}
document.addEventListener('input',e=>{if(e.target.closest('#plan'))invalidatePlan()});
function settings(m){
 const capacity=data.cards.map(c=>+(c.capacity_bytes/2**30).toFixed(2)).join(', ');
 return panel('Plan a configuration','<form class="fields" id="plan">'+
 '<label>Model<select name="model" id="planModel">'+modelOpts(m.id)+'</select></label>'+
 '<label>Workload<select name="preset" id="preset">'+opts([['chat','Everyday chat'],['coding','Coding'],['agents','Unattended agents'],['long','Long context'],['throughput','Throughput']],'chat')+'</select></label>'+
 '<label>Cards in GiB, separated by commas<input name="cards" required value="'+esc(capacity)+'"></label>'+
 (data.admin?'<label>Memory source<select name="source"><option value="file">Registered GGUF</option><option value="estimate">Manual estimate</option></select></label>':'')+
 '<label>Weights in GiB<input type="number" name="weights_gib" min="0.01" step="any" required value="'+esc(m.weights_gib)+'" '+(data.admin?'disabled':'')+'></label>'+
 '<label>Layout<select name="layout">'+opts(['auto','single','row','layer','tensor'].map(k=>[k,k]))+'</select></label>'+
 '<label>KV format<select name="kv">'+opts([['f16','F16'],['q8_0','Q8'],['tq4','TQ4']])+'</select></label>'+
 '<label>Context override<input type="number" min="1" name="ctx" placeholder="From workload"></label>'+
 '<label>Slots override<input type="number" min="1" max="8" name="slots" placeholder="From workload"></label>'+
 '<label>MTP depth<select name="mtp">'+opts([['auto','Automatic'],['0','Off'],...Array.from({length:7},(_,i)=>[i+1,i+1])])+'</select></label>'+
 '<div class="full actions"><button class="primary">Check fit</button><small>Check the estimate before saving. Active chats stay unchanged.</small></div></form>')+
 '<div id="result" aria-live="polite"></div><div id="profile" aria-live="polite"></div>';
}
const parts=[['weights_gib','Weights','weights'],['kv_gib','KV cache','kv'],['work_gib','Buffers','work']];
function fitBars(cards){
 return cards.map(c=>{
  if(!(c.budget_gib>0)||parts.some(([k])=>!Number.isFinite(c[k])))return '';
  const total=Math.max(c.budget_gib,parts.reduce((sum,[k])=>sum+c[k],0));
  let x=0;
  const bars=parts.map(([k,,name])=>{const w=600*c[k]/total,out='<rect class="m-'+name+'" x="'+x.toFixed(1)+'" y="0" width="'+Math.max(0,w-2).toFixed(1)+'" height="26"/>';x+=w;return out}).join('');
  return '<div class="fit"><div class="row"><strong>GPU '+fmt(c.index)+'</strong><span>'+(c.free_gib<0?fmt(-c.free_gib,1)+' GiB too much for ':fmt(c.free_gib,1)+' GiB free of ')+fmt(c.budget_gib,1)+' GiB</span></div>'+
   '<svg viewBox="0 0 600 26" preserveAspectRatio="none" aria-hidden="true">'+bars+'</svg></div>';
 }).join('')+'<div class="key" aria-hidden="true">'+parts.map(([,label,name])=>'<span><i class="m-'+name+'"></i>'+label+'</span>').join('')+'<span><i class="m-free"></i>Free</span></div>';
}
async function plan(form){
 invalidatePlan();
 const sequence=fitNumber;
 notice('');
 const request=Object.fromEntries(new FormData(form)), row=data.models.find(m=>m.id===request.model);
 const stamp=session;
 request.cards=request.cards.split(',').map(Number);
 for(const field of ['ctx','slots','weights_gib','mtp']){
   if(!request[field])delete request[field];else if(request[field]!=='auto')request[field]=Number(request[field]);
 }
 if(request.source==='file'){request.registered=row.id;delete request.model;delete request.weights_gib}
 else{request.model=row.family||row.id;request.model_facts=row.facts||{}}
 delete request.source;
 const result=await api('plan',request);
 if(!form.isConnected||stamp!==session||sequence!==fitNumber)return;
 const title=result.fits==null?'More information needed':result.fits?'Estimated to fit':'Does not fit this configuration';
 $('#result').innerHTML=panel(title,
 '<p>'+esc(result.tradeoff)+'</p>'+fitBars(result.cards)+table(['Card','Budget','Weights','KV','Buffers','Free'],result.cards.map(c=>['GPU '+fmt(c.index),...['budget_gib','weights_gib','kv_gib','work_gib','free_gib'].map(k=>fmt(c[k],2)+' GiB')]))+
 '<p>Estimated host allocations '+(result.host_gib==null?'unknown':fmt(result.host_gib,2)+' GiB')+'. '+(result.limiting_card==null?'':'Limiting card is GPU '+fmt(result.limiting_card)+'.')+'</p>'+
 '<dl><dt>Active settings</dt><dd>'+esc(row.id)+', '+shape(row)+'</dd><dt>Proposed settings</dt><dd>'+esc(result.settings.layout)+' layout, '+shape(result.settings)+'</dd></dl>'+
 result.warnings.map(w=>'<p>'+esc(w)+'</p>').join('')+
 '<p>'+btn('saveplan','Download plan')+'</p>');
 $('#result button').onclick=()=>saveJSON({model:row.id,request,result},'ruby-plan.json');
 await profiles.review(form,request,result);
}
async function runDoctor(button){
 const target=$('#checks'), stamp=session;
 button.disabled=true;
 target.textContent='Checking files and device readings…';
 try {
  const report=await api('doctor',{});
  if(target.isConnected && stamp===session){
   target.innerHTML='<dl>'+report.checks.map(row=>'<dt>'+esc(row.area)+' '+tag(row.level)+'</dt><dd>'+esc(row.summary)+'</dd>').join('')+'</dl>';
  }
 }catch(e){if(target.isConnected)target.textContent=e.message}
 finally{button.disabled=false}
}
function diagnostics(){
 const notes=data.models.flatMap(m=>m.advice.map(a=>'<dt>'+esc(m.id)+'</dt><dd>'+esc(a)+'</dd>')).join('');
 return panel('Server checks','<dl><dt>Connection</dt><dd>'+esc(data.source==='simulation'?'Simulated, no GPU readings':'Connected to Ruby '+data.version)+'</dd>'+
 '<dt>Request controls</dt><dd>'+esc(data.admin?'Admin access':data.controls?'Reconnect with the model admin key for controls.':'Disabled on this server.')+'</dd>'+notes+'</dl>'+
 (data.admin?'<p>'+btn('doctor','Check hardware and files')+'</p><div id="checks" aria-live="polite"></div>':'<p>Connect with the admin key for hardware and file checks or run <code>ruby doctor</code> on the server.</p>'))+
 panel('Support report','<p>Review the numeric counters before saving. Model names, prompts, files and keys are excluded. Nothing is uploaded.</p><p>'+btn('preview','Preview report')+'</p><div id="report"></div>');
}
function saveJSON(obj,name){
 const url=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:'application/json'}));
 const link=document.createElement('a');link.download=name;link.href=url;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function render(force){
 const p=page(), changed=p!==active;
 if(!changed&&!force&&v.contains(document.activeElement)&&document.activeElement.matches('select,button:focus-visible'))return;
 if(changed){
  chat.stop();profiles.reset();inspection='';
  active=p;notice('');document.title=p+' - Ruby';$('header h1').textContent=p;
  for(const a of document.querySelectorAll('nav a')){
   if(a.hash==='#'+p)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
  }
  $('header h1').focus({preventScroll:true});
 }
 if(!changed&&p==='Requests'&&$('#requestRows')&&data.ops){updateRequests();return}
 if(!changed&&['Settings','Playground','Diagnostics'].includes(p)&&data.models.length)return;
 const m=data.models.find(m=>m.id===selected);
 const installer=data.admin&&(p==='Models'||!m)?installPanel():'';
 if(!changed&&$('#installPanel')&&(p==='Models'||!m)){
  if(m&&$('#registry'))$('#registry').innerHTML=modelTable(true)+inspection;
  void installTick();
  return;
 }
 if(!m&&p!=='Diagnostics'){
  v.innerHTML=panel('Add your first model','<p>'+(data.admin?'Register a file or preview a catalog download. Restart the router after installation.':'Connect with the model admin key or use <code>ruby add NAME FILE</code> on the host.')+'</p>')+installer;
  if(data.admin)void installTick();
  return;
 }
 const views={
  Overview:()=>speed(m)+hardware()+modelTable(false),
  Models:()=>'<div id="registry">'+modelTable(true)+inspection+'</div>'+(installer||panel('Local library','<p>Connect with the model admin key to install models. You can also use <code>ruby add</code> or <code>ruby pull</code> on the host.</p>')),
  Requests:requests,Performance:()=>performance(m),Settings:()=>settings(m),Playground:chat.view,Diagnostics:diagnostics
 };
 v.innerHTML=views[p]();
 readout();
 if(p==='Models'&&data.admin)void installTick();
 if(p==='Playground')chat.mount();
}
function confirmOperation(action,id){
 const form=$('#confirm'), switching=action==='switch';
 let payload={action,id};
 form.querySelector('h2').textContent=switching?'Switch from '+id+'?':action==='cancel'?'Cancel request?':'Prioritise request?';
 form.querySelector('p').innerHTML=switching?'Active requests finish before replacement. Cached conversations may be lost.<br><br><label>New model<select name="target">'+opts(data.models.filter(m=>m.id!==id&&m.type==='chat').map(m=>[m.id,m.id]))+'</select></label>':'Request '+esc(id.slice(0,8))+' will be '+(action==='cancel'?'stopped.':'moved up the waiting list.');
 if(switching){
  payload={action,model:id,generation:data.ops.generations[id]};
  const extra=document.createElement('small');
  form.querySelector('p').append(extra);
  const show=()=>{
   const from=data.models.find(x=>x.id===id), to=data.models.find(x=>x.id===form.elements.target.value);
   extra.textContent=fmt(from?.inflight)+' active on '+id+'. The new model is '+to.state+', with '+shape(to)+'.';
  };
  form.elements.target.onchange=show;show();
 }
 confirmAction=async ()=>{
   if(switching)payload.target=form.elements.target.value;
   const stamp=session;
   notice('Waiting for the router…');
   const r=await api('action',payload);
   if(stamp!==session)return;
   if(r.outcome==='switched')selected=r.target;
   notice(r.code? r.outcome+': '+r.code.replaceAll('_',' '):r.outcome==='switched'?'Default model changed to '+r.target+'.':'Request updated.');
   await refresh(true);
 };
 $('dialog').showModal();
}
document.addEventListener('change',e=>{
 if(e.target.id==='model'){selected=e.target.value;render(true)}
 if(e.target.closest('#plan')&&e.target.name==='source')$('#plan').elements.weights_gib.disabled=e.target.value==='file';
 if(e.target.id==='planModel'){
  selected=e.target.value;
  $('#plan').elements.weights_gib.value=data.models.find(m=>m.id===selected)?.weights_gib??'';
 }
 if(e.target.closest('#plan'))invalidatePlan();
});
document.addEventListener('submit',async e=>{
 e.preventDefault();
 try{
  if(e.target.id==='plan')await plan(e.target);
  if(e.target.id==='play')await chat.play(e.target);
  if(e.target.id==='confirm'){$('dialog').close();await confirmAction()}
 }catch(err){notice(err.message)}
});
document.addEventListener('click',async e=>{
 const button=e.target.closest('[data-act]');if(!button)return;
 const {act,id}=button.dataset;
 try{
  if(act==='refresh'){inspection='';notice('');await refresh(true)}
  if(act==='logout')logout();
  if(act==='files'){
   const stamp=session;
   notice('Checking registered files...');
   const info=await api('library',{model:id});
   if(stamp!==session||active!=='Models')return;
   notice('');
   const tableRows=info.files.map(f=>[esc(f.role),esc(f.status),fmt(f.bytes/2**30,3)+' GiB']);
   inspection=panel('Files for '+esc(id),tableRows.length?
     table(['Role','Status','On disk'],tableRows)+'<p>Total on disk '+fmt(info.storage_bytes/2**30,2)+' GiB.</p>':
     empty('The model file is missing or unreadable.'),
     info.problems?'<small>Check the host with ruby library list</small>':'');
   render(true);
  }
  if(act==='configure'){selected=id;location.hash='Settings'}
  if(act==='stop')chat.stop();
  if(act==='doctor')await runDoctor(button);
  if(act==='dismiss')$('dialog').close();
  if(['switch','promote','cancel'].includes(act))confirmOperation(act,id);
  if(act==='preview'){
    const report=await api('support');
    if(!$('#report'))return;
    $('#report').innerHTML='<pre>'+esc(JSON.stringify(report,null,2))+'</pre>'+btn('save','Save report');
    $('#report button').onclick=()=>saveJSON(report,'ruby-support.json');
  }
 }catch(err){notice(err.message)}
});
