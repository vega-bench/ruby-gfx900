'use strict';

(() => {
 let bound=false, generation=0, jobVersion=0, listing=[], catalogModels=[], preview=null, job=null, busy=false, polling=false;
 const inside = selector => document.querySelector('#installPanel '+selector);
 const size = n => fmt(n / (2**30), 2)+' GiB';
 const input = (form, name) => form.elements.namedItem(name);
 const message = (section, value) => {
  const node=inside('[data-install-message="'+section+'"]');
  if(node)node.textContent=value;
 };
 const send = body => api('install',body,AbortSignal.timeout(20000));

 function jobContent(){
  if(!job)return '';
  if(job.stage==='failed')return '<p role="status">'+esc(job.error?.message || 'Installation failed.')+'</p>';
  if(job.stage==='complete')return '<p role="status">Saved <b>'+esc(job.model)+'</b>. Restart the router to make it available.</p>';
  const labels={preparing:'Preparing',downloading:'Downloading',verifying:'Verifying',registering:'Saving to the model library'};
  const detail=labels[job.stage]+(job.file?' '+job.file:'');
  return '<p>'+esc(detail)+', '+fmt(job.files_done)+' / '+fmt(job.files_total)+' files</p>'+
   (job.download_bytes?'<progress aria-label="Catalog download" max="'+esc(job.download_bytes)+'" value="'+esc(job.received_bytes)+'"></progress>'+
    '<small>'+size(job.received_bytes)+' / '+size(job.download_bytes)+'</small>':'');
 }

 function localContent(){
  return '<label>Local GGUF<select name="id" required>'+opts([['','Select a file'],...listing.map(x=>[
    x.id,x.file+' ('+size(x.bytes)+')'])],'')+'</select></label>'+
   '<label>Model ID<input name="name" required maxlength="128" placeholder="my-model" autocomplete="off"></label>'+
   '<label>Model type<select name="kind"><option value="">Chat</option><option value="embed">Embedding</option>'+
   '<option value="rerank">Reranker</option></select></label>'+
   '<div class="install-actions"><button type="submit"'+(listing.length?'':' disabled')+'>Register GGUF</button></div>';
 }

 function catalogContent(){
  return '<label>Catalog model<select name="model" required>'+opts([['','Select a model'],...catalogModels.map(x=>[x.id,x.title])],'')+
   '</select></label><label>Quantization<select name="quant" required disabled></select></label>'+
   '<label>Model ID<input name="name" required maxlength="128" autocomplete="off"></label>'+
   '<label><span><input type="checkbox" name="vision" checked disabled> Include vision projector</span></label>'+
   '<label><span><input type="checkbox" name="mtp" checked disabled> Include separate MTP head</span></label>'+
   '<div class="install-actions"><button type="submit"'+(catalogModels.length?'':' disabled')+'>Preview installation</button></div>';
 }

 function previewContent(){
  if(!preview)return '';
  const labels={missing:'Download',present:'Verify existing file',conflict:'Filename conflict'};
  const conflicts=preview.files.some(file=>file.status==='conflict');
  const active=job&&job.stage!=='complete'&&job.stage!=='failed';
  return '<p><b>'+esc(preview.title)+'</b>, '+esc(preview.quant)+', '+size(preview.download_bytes)+
   ' to download. Register as <b>'+esc(preview.name)+'</b>.</p>'+
   table(['File','Size','Action'],preview.files.map(file=>[esc(file.file),size(file.bytes),esc(labels[file.status])]))+
   (conflicts?'<p>A file conflicts with the catalog. Check it on the host before installing.</p>':
    preview.ticket?'<div class="install-actions"><button class="primary" type="button" data-install-op="download"'+
     (active?' disabled':'')+'>'+(preview.download_bytes?'Confirm download and register':'Verify files and register')+'</button></div>':
    '<p>Catalog downloads are disabled in simulation.</p>');
 }

 function renderJob(){
  const node=inside('.install-job');
  if(node)node.innerHTML=jobContent();
  const button=inside('[data-install-op="download"]');
  if(button)button.disabled=busy||!!(job&&job.stage!=='complete'&&job.stage!=='failed');
 }

 function setPreview(value){
  preview=value;
  const node=inside('.install-preview');
  if(node)node.innerHTML=previewContent();
 }

 function chooseCatalog(form){
  const selected=catalogModels.find(row=>row.id===input(form,'model').value);
  const quant=input(form,'quant');
  quant.disabled=!selected;
  quant.innerHTML=opts(selected?selected.quants.map(value=>[value,value]):[],selected?.quants[0]);
  input(form,'name').value=selected?.id || '';
  input(form,'vision').disabled=!selected?.vision;
  input(form,'mtp').disabled=!selected?.mtp;
 }

 async function operate(action, form, button){
  if(busy)return;
  busy=true;
  if(button)button.disabled=true;
  const stamp=generation;
  const section=['discover','register'].includes(action)?'local':'catalog';
  message(section,'');
  try{
   if(action==='discover'){
    const result=await send({action});
    if(stamp!==generation)return;
    listing=result.files;
    const target=inside('[data-install-form="register"]');
    if(target)target.innerHTML=localContent();
    message(section,result.limited?'Showing a limited scan.':listing.length?'':'No unregistered model GGUFs found.');
   }else if(action==='register'){
    const fields=new FormData(form);
    const result=await send({action,id:fields.get('id'),name:fields.get('name'),kind:fields.get('kind')||null});
    if(stamp!==generation)return;
    listing=listing.filter(row=>row.id!==fields.get('id'));
    const target=inside('[data-install-form="register"]');
    if(target)target.innerHTML=localContent();
    message(section,'Saved '+result.model+'. Restart the router to make it available.');
   }else if(action==='catalog'){
    const result=await send({action});
    if(stamp!==generation)return;
    catalogModels=result.models;
    const target=inside('[data-install-form="preview"]');
    if(target)target.innerHTML=catalogContent();
    setPreview(null);
   }else if(action==='preview'){
    const fields=new FormData(form);
    setPreview(null);
    const body={action,model:fields.get('model'),quant:fields.get('quant'),name:fields.get('name'),
     vision:fields.has('vision'),mtp:fields.has('mtp')};
    const result=await send(body);
    if(stamp!==generation)return;
    if(['model','quant','name','vision','mtp'].some(name=>{
     const node=input(form,name);
     return node.type==='checkbox' ? (!node.disabled&&node.checked)!==body[name] : node.value!==body[name];
    }))return;
    const title=catalogModels.find(row=>row.id===body.model)?.title || body.model;
    setPreview({...result,name:body.name,quant:body.quant,title});
   }else if(action==='download'){
    const result=await send({action,ticket:preview.ticket,confirm:true});
    if(stamp!==generation)return;
    jobVersion++;
    job=result.job;
    setPreview(null);
    renderJob();
   }
  }catch(error){
   if(stamp===generation)message(section,error.message);
  }finally{
   if(stamp===generation){
    busy=false;
    if(button)button.disabled=false;
    renderJob();
   }
  }
 }

 function bind(){
  if(bound)return;
  bound=true;
  document.addEventListener('click',event=>{
   const button=event.target.closest('#installPanel [data-install-op]');
   if(button)void operate(button.dataset.installOp,null,button);
  });
  document.addEventListener('submit',event=>{
   const form=event.target;
   if(!form.matches('#installPanel [data-install-form]'))return;
   event.preventDefault();
   void operate(form.dataset.installForm,form,event.submitter);
  });
  document.addEventListener('change',event=>{
   const form=event.target.closest('#installPanel [data-install-form="preview"]');
   if(!form)return;
   if(event.target.name==='model')chooseCatalog(form);
   setPreview(null);
  });
  document.addEventListener('input',event=>{
   if(event.target.matches('#installPanel [data-install-form="preview"] input[name="name"]'))setPreview(null);
  });
 }

 window.installPanel=()=>{
  bind();
  return '<div id="installPanel">'+panel('Install models',
   '<div class="install-section"><h3>Local GGUFs</h3><p>Scan the managed model folder for existing GGUFs.</p>'+
   '<button type="button" data-install-op="discover">Scan model folder</button>'+
   '<form class="fields" data-install-form="register">'+(listing.length?localContent():'')+'</form>'+
   '<p role="status" data-install-message="local"></p></div>'+
   '<div class="install-section"><h3>Ruby catalog</h3><button type="button" data-install-op="catalog">Browse catalog</button>'+
   '<form class="fields" data-install-form="preview">'+(catalogModels.length?catalogContent():'')+'</form>'+
   '<p role="status" data-install-message="catalog"></p><div class="install-preview">'+previewContent()+'</div>'+
   '<div class="install-job">'+jobContent()+'</div></div>')+'</div>';
 };

 // Called by the app's existing refresh loop after the Models panel is mounted.
 window.installTick=async()=>{
  if(polling||busy||!inside('.install-job'))return;
  polling=true;
  const stamp=generation, version=jobVersion;
  try{
   const result=await send({action:'status'});
   if(stamp===generation&&version===jobVersion&&!busy){job=result.job;renderJob();}
  }catch{
   // Keep the last known status during a transient console outage.
  }finally{
   if(stamp===generation)polling=false;
  }
 };

 window.installReset=()=>{
  generation++;
  listing=[];catalogModels=[];preview=job=null;busy=polling=false;
 };
})();
