'use strict';
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const categoryNames = ['KARAKTER','SİLAH','ODA'];
const categories = [Array.from({length:6},(_,i)=>i),Array.from({length:6},(_,i)=>i+6),Array.from({length:9},(_,i)=>i+12)];
const category = c => c < 6 ? 0 : c < 12 ? 1 : 2;
const fmt = (v,d=1) => Number(v).toLocaleString('tr-TR',{maximumFractionDigits:d,minimumFractionDigits:d});
const pct = v => `${fmt(v*100)}%`;
let config, state, mode='sim', busy=false, playing=false, playTimer=null, forceSetup=false;
let labels={}, selectedHand=new Set(), selectedRooms=new Set(categories[2]), roomSelectionMode='allow';
const store = {get(k){try{return JSON.parse(localStorage.getItem(k));}catch{return null;}},set(k,v){try{localStorage.setItem(k,JSON.stringify(v));}catch{}}};
labels=store.get('cluedo-labels-v1')||{};
function cardName(c){return labels[c]||config.cards[c].name;}
function names(){return state?.names||[];}
function triple(cards,separator=' · '){return cards.map(c=>cardName(c)).join(separator);}
function options(values,label,selected){return values.map(v=>`<option value="${v}"${String(v)===String(selected)?' selected':''}>${esc(label(v))}</option>`).join('');}
function fill(id,values,label,preferred){const el=$(id), old=preferred??el.value;el.innerHTML=options(values,label,old);}
function clearError(){$('error').hidden=true;}
function error(message){$('error').textContent=message;$('error').hidden=false;$('status').textContent=message;stopPlay();}
async function request(path,data){
  let response;
  try{response=await fetch(path,data===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});}
  catch{throw new Error('Yerel sunucuya ulaşılamıyor. Dashboard komutunun çalıştığını kontrol et.');}
  const body=await response.json();
  if(!response.ok)throw new Error(body.error||'İşlem tamamlanamadı.');
  return body;
}
function syncControls(){
  const sim=mode==='sim';
  $('sim-step').disabled=busy||!sim||!state?.initialized||state.view.done;
  $('sim-play').disabled=!sim||!state?.initialized||state.view.done||(busy&&!playing);
  $('sim-play').textContent=playing?'Ⅱ Duraklat':'▶ Otomatik oynat';
  $('undo-event').disabled=busy||!state?.view?.events.length;
  $('export-button').hidden=mode!=='assistant'||!state?.initialized;
  $('setup-close').hidden=!state?.initialized;
  if(mode==='assistant')$('event-form').querySelector('button[type="submit"]').disabled=busy||!state?.initialized||state.view.done;
}
async function work(fn){
  if(busy)return null;busy=true;clearError();document.body.classList.add('busy');
  const disabled=new Map([...document.querySelectorAll('button')].map(el=>[el,el.disabled]));
  for(const el of disabled.keys())if(!(el.id==='sim-play'&&playing))el.disabled=true;
  try{return await fn();}catch(e){error(e.message);return null;}
  finally{busy=false;document.body.classList.remove('busy');for(const [el,was] of disabled)el.disabled=was;syncControls();}
}
function stopPlay(){playing=false;clearTimeout(playTimer);if(config)syncControls();}
async function autoStep(){
  if(!playing||mode!=='sim')return;
  await work(async()=>render(await request('/api/sim/step',{})));
  if(state?.view?.done)stopPlay();
  if(playing)playTimer=setTimeout(autoStep,1000);
}
function decorateMode(){
  $('tab-sim').classList.toggle('active',mode==='sim');$('tab-assistant').classList.toggle('active',mode==='assistant');
  $('tab-sim').setAttribute('aria-pressed',mode==='sim');$('tab-assistant').setAttribute('aria-pressed',mode==='assistant');
  $('sim-controls').hidden=mode!=='sim';$('assistant-intro').hidden=mode!=='assistant';
  $('mode-label').textContent=mode==='sim'?'MODEL GÖZLEMEVİ':'GERÇEK OYUN · KARAR YARDIMCISI';
  $('title').textContent=mode==='sim'?'Bir sorunun arkasındaki düşünce.':'Masadaki ipuçlarını birleştir.';
  $('subtitle').textContent=mode==='sim'?'Oyunu adım adım ilerlet. Ajanın bildiklerini, olası çözümleri ve bir sonraki sorusunu birlikte gör.':'Steam’de gördüğün soruları ve cevapları kaydet. Ajan, elindeki bilgiyle bir sonraki hamleni değerlendirsin.';
}
async function setMode(next){stopPlay();forceSetup=false;mode=next;store.set('cluedo-mode',mode);decorateMode();await work(async()=>render(await request(`/api/state?mode=${mode}`)));}
function render(next){
  state=next;mode=next.mode;decorateMode();
  $('setup-panel').hidden=mode!=='assistant'||(state.initialized&&!forceSetup);
  $('workspace').hidden=!state.initialized||forceSetup;
  if(!state.initialized){syncControls();return;}
  const v=state.view,p=state.prediction;
  const rule=state.room_rule||{mode:'allow',selected:p.rooms};
  roomSelectionMode=rule.mode;selectedRooms=new Set(rule.selected);$('room-selection-mode').value=roomSelectionMode;
  if(mode==='assistant'){store.set('cluedo-session-v1',state.session);}
  else{fill('sim-viewer',Array.from({length:v.n_players},(_,i)=>i),i=>`Oyuncu ${i+1}`,v.seat);$('sim-players').value=v.n_players;$('sim-seed').value=state.seed;}
  $('real-tools').hidden=mode!=='assistant';$('event-panel').hidden=mode!=='assistant';
  $('stat-turn').textContent=String(v.turn).padStart(2,'0');
  $('stat-current').textContent=v.done?'Oyun tamamlandı':`Sıradaki: ${names()[v.current]}`;
  $('stat-confidence').textContent=pct(p.hypotheses[0]?.probability||0);
  $('stat-entropy').textContent=fmt(Math.max(0,p.entropy_bits),2);
  $('world-label').textContent=p.exact?'GEÇERLİ TAM DAĞILIM':'DAĞILIM ÖRNEĞİ';
  $('stat-worlds').textContent=p.feasible_deals.toLocaleString('tr-TR');
  $('stat-method').textContent=p.exact?'3 oyuncu · eksiksiz mantıksal sayım':'4–6 oyuncu · yaklaşık MCMC';
  $('footer-method').textContent=`${p.exact?'Zarf olasılığı: mantıksal sayım':'Zarf olasılığı: yaklaşık örnekleme'} · Soru puanları: ${p.sampled_deals} örnek`;
  $('seat-label').textContent=`${v.n_players} OYUNCU`;
  $('player-list').innerHTML=names().map((name,i)=>`<div class="player${i===v.current?' current':''}${!v.active[i]?' eliminated':''}"><span class="avatar">${String(i+1).padStart(2,'0')}</span><div><div class="player-name">${esc(name)}</div><div class="player-meta">${v.hand_sizes[i]} kart · ${!v.active[i]?'elendi, kart gösterir':i===v.current&&!v.done?'sırası geliyor':'oyunda'}</div></div>${i===v.seat?'<span class="player-you">BAKIŞ</span>':''}</div>`).join('');
  $('hand-owner').textContent=`${names()[v.seat]} · yalnızca bu el görünür`;
  $('own-hand').innerHTML=v.hand.map(c=>`<div class="mini-card ${['suspect','weapon','room'][category(c)]}">${esc(cardName(c))}</div>`).join('');
  $('game-finished').hidden=!v.done;
  if(v.done){const winning=v.events.find(e=>e.kind==='accuse'&&e.correct);const solution=state.revealed_envelope||winning?.cards;$('game-finished').textContent=`${v.winner===null?'Kazanan çıkmadı':`${names()[v.winner]} kazandı`}.${solution?` Zarf: ${triple(solution)}.`:''}`;stopPlay();}
  renderRooms();renderPredictions();renderTimeline();renderNotebook();
  if(mode==='assistant')fillEventForm();
  syncControls();$('status').textContent=`${v.turn} kayıt. En olası zarf ${pct(p.hypotheses[0]?.probability||0)}.`;
}
function renderRooms(){
  const p=state.prediction;
  $('room-help').textContent=`${names()[state.view.seat]} için geçerli. ${roomSelectionMode==='allow'?'Seçtiğin odalardan birini ajan kendisi seçer. Tek odaya sabitlemek için yalnızca onu seç.':'İşaretlediğin odalara soru önerilmez; ajan kalan odalar arasından seçim yapar.'} Ulaşım kısıtı, suçun hangi odada olabileceği bilgisini değiştirmez.`;
  $('room-access-count').textContent=`${p.rooms.length} / 9 oda açık`;
  const chosen=p.recommended_room;
  $('room-summary').textContent=chosen!==null&&chosen!==undefined?`Uygulanan kısıta göre önerilen oda: ${cardName(chosen)} · ${p.legal_question_count} yasal soru kombinasyonu`:
    p.safe?'Çözüm doğrulandı; suçlama oda erişim filtresinden bağımsızdır.':!p.rooms.length?'Hiçbir oda açık değil. Soru önerisi için en az bir oda aç.':'Bu oyuncu için yeni soru önerisi yok.';
  $('room-grid').innerHTML=categories[2].map((c,i)=>{
    const r=p.room_choices?.find(r=>r.room===c),open=p.rooms.includes(c),selected=selectedRooms.has(c);
    return `<button type="button" data-room="${c}" class="room-tile allowed${selected?' selected':''}${selected&&roomSelectionMode==='block'?' blocked-selection':''}${!open?' inaccessible':''}" aria-pressed="${selected}"><span class="room-num">ODA ${String(i+1).padStart(2,'0')} · ${open?'AÇIK':'YASAK'}</span><span class="room-check">${selected?(roomSelectionMode==='block'?'×':'✓'):'○'}</span><span class="room-name">${esc(cardName(c))}${chosen===c?'<span class="room-recommended">ÖNERİ</span>':''}</span><span class="room-prob-label">Ajanın oda ağırlığı <b>${pct(r?.policy_probability||0)}</b></span><span class="probability-track policy-track"><span style="width:${(r?.policy_probability||0)*100}%"></span></span><span class="room-prob-label">Zarfta olma olasılığı <b>${pct(p.envelope_marginals[c])}</b></span><span class="probability-track"><span style="width:${p.envelope_marginals[c]*100}%"></span></span></button>`;
  }).join('');
  for(const el of $('room-grid').querySelectorAll('[data-room]'))el.addEventListener('click',()=>{stopPlay();const c=Number(el.dataset.room);selectedRooms.has(c)?selectedRooms.delete(c):selectedRooms.add(c);renderRooms();roomDraftNotice();});
}
function roomDraftNotice(){$('room-help').textContent='Seçim değişti. Öneriler son uygulanan kısıta göre gösteriliyor; yeni seçim için “Oda kısıtını uygula” düğmesine bas.';}
function renderPredictions(){
  const p=state.prediction,a=p.actions[0],v=state.view;
  $('recommendation-title').textContent=v.done?'Dosya kapandı.':!v.active[v.seat]?'Soru hakkı sona erdi.':!a?'Önce uygun odayı seç.':a.kind==='accuse'?'Çözüm doğrulandı.':`${names()[v.seat]} için önerilen soru`;
  $('recommended-action').innerHTML=!a?`<p class="muted small">${v.done?'Oyun sonucunu ve kanıt defterini inceleyebilirsin.':!v.active[v.seat]?'Kart göstermeye devam edebilirsin; yeni soru veya suçlama yapamazsın.':'Bu tur soru sorabileceğin odaları işaretle. Hiçbir oda seçilmediğinde soru önerilmez.'}</p>`:
    `${a.kind==='accuse'?'<p class="proof">✓ Alternatif çözümler mantıksal olarak elendi.</p>':''}<div class="recommendation-cards">${a.cards.map((c,i)=>`<div class="rec-card"><span class="category-icon">${['♟','†','◇'][i]}</span><div><small>${categoryNames[i]}</small><b>${esc(cardName(c))}</b></div></div>`).join('')}</div><div class="rec-metrics"><div><strong>${pct(a.policy_probability)}</strong><small>Politika seçim ağırlığı</small></div><div><strong>${fmt(a.information_bits,2)} bit</strong><small>Beklenen bilgi kazancı</small></div></div>${mode==='assistant'&&a.kind==='suggest'?'<button id="use-recommendation" type="button" class="button ghost full">Soruyu gözlem formuna aktar ↓</button>':''}`;
  $('use-recommendation')?.addEventListener('click',()=>{const a=state.prediction.actions[0];$('event-actor').value=state.view.seat;$('event-kind').value='suggest';['event-suspect','event-weapon','event-room'].forEach((id,i)=>$(id).value=a.cards[i]);updateEventFields();$('event-panel').scrollIntoView({behavior:'smooth',block:'center'});});
  $('action-ranking').innerHTML=p.actions.slice(1).map(a=>`<div class="action-row"><div><b>${esc(triple(a.cards))}</b><span>${pct(a.policy_probability)}</span></div><small class="muted">${fmt(a.information_bits,2)} bit · ${a.kind==='accuse'?'suçlama':'soru'}</small></div>`).join('')||'<p class="muted small">Başka bir yasal karar yok.</p>';
  $('hypotheses').innerHTML=p.hypotheses.map((h,i)=>`<div class="hypothesis"><div class="hypothesis-head"><span class="hypothesis-number">${i+1}</span><span class="hypothesis-name">${esc(triple(h.cards,' / '))}</span><span class="hypothesis-percent">${pct(h.probability)}</span></div><div class="probability-track"><span style="width:${h.probability*100}%"></span></div></div>`).join('');
}
function renderTimeline(){
  const v=state.view;$('event-count').textContent=`${v.events.length} gözlem`;
  $('timeline').innerHTML=[...v.events].reverse().map(e=>{
    const result=e.kind==='accuse'?(e.correct?'Doğru suçlama · oyun bitti':'Yanlış suçlama · soru hakkını kaybetti'):`${e.passed.length?`Geçenler: ${e.passed.map(i=>names()[i]).join(', ')}. `:''}${e.responder===null?'Kimse cevaplayamadı.':`İlk cevap: ${names()[e.responder]}.`}`;
    return `<article class="timeline-event"><div class="event-line"><span class="event-turn">${String(e.turn+1).padStart(2,'0')}</span><span class="event-actor">${esc(names()[e.actor])} · ${e.kind==='accuse'?'suçlama':'soru'}</span></div><div class="event-cards">${esc(triple(e.cards,' / '))}</div><div class="event-result">${esc(result)}</div>${e.shown!==null?`<span class="private-show">◈ Görünen kart: ${esc(cardName(e.shown))}</span>`:e.responder!==null?'<div class="event-result">Gösterilen kart bu bakış açısından bilinmiyor.</div>':''}</article>`;
  }).join('')||'<p class="empty">Henüz soru sorulmadı. İlk gözlemle defter dolmaya başlayacak.</p>';
}
function renderNotebook(){
  const p=state.prediction;
  $('notebook-head').innerHTML=`<tr><th>KART</th><th>ZARF</th>${names().map(n=>`<th>${esc(n)}</th>`).join('')}</tr>`;
  $('notebook-body').innerHTML=config.cards.map(({id:c})=>`<tr${c===6||c===12?' class="category-break"':''}><td>${esc(cardName(c))}</td>${p.ownership[c].map((v,o)=>{
    const possible=p.possible_owners[c].includes(o),certain=p.possible_owners[c].length===1&&possible;
    // Sample agreement is not a logical ownership proof.
    return `<td class="${!possible?'impossible':certain?'certain':o===0?'envelope':'possible'}" title="${esc(!possible?'Mantıksal olarak imkânsız':certain?'Mantıksal olarak kesin':p.exact?'Geçerli dağılımlardaki oran':'Yaklaşık örnek oranı; sıfır görünmesi imkânsızlık kanıtı değildir')}">${!possible?'—':certain?'✓':v===0?'~0%':pct(v)}</td>`;
  }).join('')}</tr>`).join('');
}
function setupPlayers(){
  const n=Number($('real-players').value), seats=Array.from({length:n},(_,i)=>i);
  fill('real-seat',seats,i=>`Koltuk ${i+1}`);fill('real-start',seats,i=>`Koltuk ${i+1}`);
  $('real-names').value=seats.map(i=>i===Number($('real-seat').value)?'Ben':`Oyuncu ${i+1}`).join(', ');
  $('real-sizes').value=seats.map(i=>Math.floor(18/n)+(i<18%n?1:0)).join(', ');
  updateHandCount();
}
function renderHandPicker(){
  $('hand-picker').innerHTML=categories.map((cards,i)=>`<div class="hand-category"><h4>${categoryNames[i]}</h4>${cards.map(c=>`<label class="hand-choice"><input type="checkbox" value="${c}"${selectedHand.has(c)?' checked':''}><span>${esc(cardName(c))}</span></label>`).join('')}</div>`).join('');
  $('hand-picker').querySelectorAll('input').forEach(el=>el.addEventListener('change',()=>{const c=Number(el.value);el.checked?selectedHand.add(c):selectedHand.delete(c);updateHandCount();}));
}
function updateHandCount(){const sizes=$('real-sizes').value.split(',').map(Number);$('hand-count').textContent=`${selectedHand.size} / ${sizes[Number($('real-seat').value)]||'?'} seçili`;}
function fillEventForm(){
  const seats=Array.from({length:state.view.n_players},(_,i)=>i).filter(i=>state.view.active[i]);
  fill('event-actor',seats,i=>names()[i],state.view.current);
  categories.forEach((cards,i)=>fill(['event-suspect','event-weapon','event-room'][i],cards,cardName));
  $('event-form').querySelector('button[type="submit"]').disabled=state.view.done;
  updateEventFields();
}
function updateEventFields(){
  if(!state?.initialized||mode!=='assistant')return;
  const v=state.view,actor=Number($('event-actor').value),kind=$('event-kind').value;
  $('refutation-fields').hidden=kind!=='suggest';$('accusation-fields').hidden=kind!=='accuse';
  const responders=Array.from({length:v.n_players-1},(_,i)=>(actor+i+1)%v.n_players);
  const old=$('event-responder').value;
  $('event-responder').innerHTML='<option value="">Kimse cevaplayamadı</option>'+options(responders,i=>names()[i],old);
  const responder=$('event-responder').value===''?null:Number($('event-responder').value);
  const cards=['event-suspect','event-weapon','event-room'].map(id=>Number($(id).value));
  const visible=responder!==null&&(actor===v.seat||responder===v.seat);
  const shown=$('event-shown').value;
  $('event-shown').innerHTML='<option value="">Bilinmiyor / kart görülmedi</option>'+options(visible?cards.filter(c=>responder!==v.seat||v.hand.includes(c)):[],cardName,shown);
  $('event-shown').disabled=!visible;
  if(!visible)$('event-shown').value='';
  $('event-help').textContent=kind==='accuse'?'Suçlama kartlarını ve Steam’de görülen sonucu kaydet. Yanlış suçlayan oyuncu kart göstermeye devam eder.':responder===null?'Diğer bütün oyuncuların sırayla cevap veremediği kaydedilecek.':visible?'Sana gösterilen veya senin gösterdiğin kartı biliyorsan seç. Bilmiyorsan yalnızca herkese açık cevap bilgisi kullanılır.':'Bu iki oyuncu arasındaki kart sana gizli. Model yalnızca cevap veren oyuncuda bu üç karttan en az birinin olduğunu bilir.';
}
function renderAliases(){
  $('alias-fields').innerHTML=config.cards.map(c=>`<label><span>${esc(c.name)}</span><input maxlength="60" data-alias="${c.id}" value="${esc(cardName(c.id))}" aria-label="${esc(c.name)} için görünen ad"></label>`).join('');
  $('alias-fields').querySelectorAll('input').forEach(el=>el.addEventListener('change',()=>{const text=el.value.trim();if(text)labels[el.dataset.alias]=text;else delete labels[el.dataset.alias];store.set('cluedo-labels-v1',labels);renderHandPicker();if(state)render(state);renderAliases();}));
}
function acceptLabels(data){if(data&&typeof data==='object'&&!Array.isArray(data)){labels={};for(const [k,v] of Object.entries(data))if(/^\d+$/.test(k)&&Number(k)<21&&typeof v==='string'&&v.trim()&&v.length<=60)labels[k]=v;store.set('cluedo-labels-v1',labels);renderAliases();renderHandPicker();}}
$('tab-sim').addEventListener('click',()=>{if(!busy)setMode('sim');});$('tab-assistant').addEventListener('click',()=>{if(!busy)setMode('assistant');});
$('sim-new').addEventListener('click',()=>{stopPlay();work(async()=>render(await request('/api/sim/new',{players:Number($('sim-players').value),seed:Number($('sim-seed').value),viewer:0})));});
$('sim-random-seed').addEventListener('click',()=>{
  stopPlay();const previous=Number($('sim-seed').value),random=new Uint32Array(1);let seed;
  do{crypto.getRandomValues(random);seed=random[0]&0x7fffffff;}while(seed===previous);
  $('sim-seed').value=seed;
  $('status').textContent=`Yeni tohum: ${seed}. Bu tohumla başlamak için Yeni oyun düğmesine bas.`;
});
$('sim-viewer').addEventListener('change',()=>{stopPlay();work(async()=>render(await request('/api/sim/viewer',{viewer:Number($('sim-viewer').value)})));});
$('sim-step').addEventListener('click',()=>{stopPlay();work(async()=>render(await request('/api/sim/step',{})));});
$('sim-play').addEventListener('click',()=>{if(playing){stopPlay();return;}playing=true;syncControls();autoStep();});
$('real-players').addEventListener('change',setupPlayers);$('real-seat').addEventListener('change',updateHandCount);$('real-sizes').addEventListener('input',updateHandCount);
$('setup-form').addEventListener('submit',e=>{e.preventDefault();work(async()=>{const data={players:Number($('real-players').value),seat:Number($('real-seat').value),starting_player:Number($('real-start').value),names:$('real-names').value.split(',').map(s=>s.trim()),hand_sizes:$('real-sizes').value.split(',').map(s=>Number(s.trim())),hand:[...selectedHand]};const next=await request('/api/assistant/new',data);forceSetup=false;render(next);});});
$('real-new').addEventListener('click',()=>{forceSetup=true;selectedHand=new Set();renderHandPicker();updateHandCount();render(state);$('setup-panel').scrollIntoView({behavior:'smooth'});});
$('setup-close').addEventListener('click',()=>{forceSetup=false;render(state);});
['event-actor','event-kind','event-suspect','event-weapon','event-room','event-responder'].forEach(id=>$(id).addEventListener('change',updateEventFields));
$('event-form').addEventListener('submit',e=>{e.preventDefault();work(async()=>{const data={actor:Number($('event-actor').value),kind:$('event-kind').value,cards:['event-suspect','event-weapon','event-room'].map(id=>Number($(id).value))};if(data.kind==='suggest'){data.responder=$('event-responder').value===''?null:Number($('event-responder').value);data.shown=$('event-shown').value===''?null:Number($('event-shown').value);}else data.correct=$('event-correct').value==='true';const next=await request('/api/assistant/event',data);$('event-kind').value='suggest';$('event-responder').value='';$('event-shown').value='';render(next);});});
$('undo-event').addEventListener('click',()=>work(async()=>render(await request('/api/assistant/undo',{}))));
$('room-selection-mode').addEventListener('change',()=>{stopPlay();const open=new Set(categories[2].filter(c=>roomSelectionMode==='allow'?selectedRooms.has(c):!selectedRooms.has(c)));roomSelectionMode=$('room-selection-mode').value;selectedRooms=new Set(categories[2].filter(c=>roomSelectionMode==='allow'?open.has(c):!open.has(c)));renderRooms();roomDraftNotice();});
$('rooms-all').addEventListener('click',()=>{stopPlay();selectedRooms=new Set(categories[2]);renderRooms();roomDraftNotice();});
$('rooms-clear').addEventListener('click',()=>{stopPlay();selectedRooms=new Set();renderRooms();roomDraftNotice();});
$('rooms-save').addEventListener('click',()=>{stopPlay();work(async()=>render(await request(`/api/${mode==='assistant'?'assistant':'sim'}/rooms`,{mode:roomSelectionMode,rooms:[...selectedRooms]})));});
$('import-button').addEventListener('click',()=>{$('import-file').click();});
$('import-file').addEventListener('change',e=>{const file=e.target.files[0];if(!file)return;stopPlay();work(async()=>{if(file.size>1024*1024)throw new Error('Kayıt dosyası en fazla 1 MB olabilir.');const data=JSON.parse(await file.text());const next=await request('/api/assistant/import',data);acceptLabels(data.labels);forceSetup=false;mode='assistant';store.set('cluedo-mode',mode);render(next);});e.target.value='';});
$('export-button').addEventListener('click',()=>{if(!state?.session)return;const blob=new Blob([JSON.stringify({...state.session,labels},null,2)],{type:'application/json'});const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`cluedo-kayit-${new Date().toISOString().slice(0,10)}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
$('aliases-reset').addEventListener('click',()=>{labels={};store.set('cluedo-labels-v1',labels);renderAliases();renderHandPicker();if(state)render(state);});
async function boot(){
  await work(async()=>{config=await request('/api/config');$('model-name').textContent=`PPO · ${config.trained_episodes} oyun eğitim`;renderHandPicker();renderAliases();setupPlayers();const saved=store.get('cluedo-session-v1');if(saved){try{await request('/api/assistant/import',saved);}catch(e){error(`Önceki oturum yüklenemedi: ${e.message}`);}}mode=store.get('cluedo-mode')==='assistant'?'assistant':'sim';decorateMode();render(await request(`/api/state?mode=${mode}`));});
}
boot();
