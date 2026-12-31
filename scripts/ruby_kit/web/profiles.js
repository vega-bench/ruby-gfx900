'use strict';
const profiles = (() => {
 let revision = 0;
 const reset = () => { revision++; };
 const rows = [['ctx','Context per slot'],['slots','Slots'],['kv','KV format'],['mtp','MTP depth'],['layout','Layout']];
 const cell = value => esc(Number.isFinite(value) ? fmt(value) : value);
 async function review(form, plan, result) {
  const target = $('#profile');
  if (!target || result.fits !== true || !plan.registered || !data.admin) return;
  if (!['single','layer'].includes(result.settings.layout)) {
   target.innerHTML = '<p>For this split, use the standalone launcher on the host.</p>';
   return;
  }
  const generation = ++revision;
  const current = () => generation === revision && target.isConnected && form.isConnected;
  const fetchPreview = async () => {
   let view;
   try { view = await api('profiles', {action:'preview',plan}); }
   catch(e) { if(current()) target.textContent = e.message; return; }
   if (!current()) return;
   const {active,saved,proposed} = view;
   const diff = rows.map(([key,label])=>[label,cell(active[key]),cell(saved[key]),
    saved[key] === proposed[key] ? cell(proposed[key]) : '<strong class="changed">'+cell(proposed[key])+'</strong>']);
   target.innerHTML = panel('Review launch settings',table(['Setting','In use','Saved','Proposed'],diff)+
     (view.custom?'<p class="warn">This launch needs environment overrides. Protected cold loading will be unavailable.</p>':'')+
     '<p>Save to the router registry for the next restart. Ruby keeps a backup and leaves active chats running.</p>'+
     (rows.some(([key])=>saved[key]!==proposed[key])?btn('save-profile','Save settings'):
      '<small>'+(view.restart?'Already saved. Restart the router to apply these settings.':'These values are already saved.')+'</small>'));
   const save = target.querySelector('[data-act="save-profile"]');
   if (!save) return;
   save.onclick = () => {
    const dialog = $('#confirm');
    dialog.querySelector('h2').textContent = 'Save settings for '+plan.registered+'?';
    dialog.querySelector('p').textContent = 'Replace the saved settings and keep a backup. Restart the router later to apply them.';
    confirmAction = async () => {
     if (!current()) return;
     save.disabled = true;
     try {
      const r = await api('profiles',{action:'save',plan,revision:view.revision});
      if (!current()) return;
      await fetchPreview();
      if(current()) notice(r.restart?'Settings saved. Restart the router to apply them.':'Saved settings now match the running model.');
     } catch(e) {
      if(!current()) return;
      if(e.status === 409) await fetchPreview();
      else save.disabled = false;
      if(current()) notice(e.message);
     }
    };
    $('dialog').showModal();
   };
  };
  await fetchPreview();
 }
 return {review,reset};
})();
