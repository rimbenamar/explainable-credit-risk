'use strict';
const $ = (id) => document.getElementById(id);
const fields = {
  credit_amount: ['Montant du crédit (DM)'], duration: ['Durée (mois)'],
  purpose: ['Objet du crédit', {A40:'Voiture neuve',A41:'Voiture d’occasion',A42:'Mobilier / équipement',A43:'Radio / télévision',A44:'Électroménager',A45:'Réparations',A46:'Études',A47:'Vacances',A48:'Reconversion',A49:'Activité professionnelle',A410:'Autre'}],
  installment_rate: ['Taux de remboursement (% du revenu disponible)'],
  checking_status: ['Compte courant', {A11:'Solde négatif',A12:'0 à 199 DM',A13:'≥ 200 DM / salaire domicilié',A14:'Aucun compte'}],
  savings: ['Épargne', {A61:'Moins de 100 DM',A62:'100 à 499 DM',A63:'500 à 999 DM',A64:'≥ 1 000 DM',A65:'Inconnue / aucune'}],
  credit_history: ['Historique de crédit', {A30:'Aucun crédit / tous remboursés',A31:'Crédits de cette banque remboursés',A32:'Crédits en cours sans retard',A33:'Retards antérieurs',A34:'Compte critique / autres crédits'}],
  existing_credits: ['Crédits existants dans la banque'],
  other_installment_plans: ['Autres remboursements', {A141:'Banque',A142:'Magasins',A143:'Aucun'}],
  other_debtors: ['Co-emprunteur / garant', {A101:'Aucun',A102:'Co-emprunteur',A103:'Garant'}],
  age: ['Âge (années)'],
  employment: ['Ancienneté professionnelle', {A71:'Sans emploi',A72:'Moins d’un an',A73:'1 à moins de 4 ans',A74:'4 à moins de 7 ans',A75:'7 ans ou plus'}],
  job: ['Situation professionnelle', {A171:'Sans emploi / non qualifié non-résident',A172:'Non qualifié résident',A173:'Employé qualifié / fonctionnaire',A174:'Cadre / indépendant / hautement qualifié'}],
  residence_since: ['Ancienneté de résidence (code 1–4)'],
  housing: ['Logement', {A151:'Locataire',A152:'Propriétaire',A153:'Hébergé gratuitement'}],
  property: ['Patrimoine', {A121:'Immobilier',A122:'Épargne logement / assurance vie',A123:'Véhicule / autre',A124:'Inconnu / aucun'}],
  dependents: ['Personnes à charge'],
  personal_status: ['Statut personnel (historique)', {A91:'Homme divorcé / séparé',A92:'Femme divorcée / séparée / mariée',A93:'Homme célibataire',A94:'Homme marié / veuf',A95:'Femme célibataire'}],
  telephone: ['Téléphone enregistré', {A191:'Non',A192:'Oui'}],
  foreign_worker: ['Travailleur étranger', {A201:'Oui',A202:'Non'}]
};
const groups = [
  ['01 · Financement',['credit_amount','duration','purpose','installment_rate']],
  ['02 · Situation financière',['checking_status','savings','credit_history','existing_credits','other_installment_plans','other_debtors']],
  ['03 · Profil et résidence',['age','employment','job','residence_since','housing','property','dependents','personal_status','telephone','foreign_worker']]
];
const fmt = (n, digits=2) => Number(n).toLocaleString('fr-FR',{minimumFractionDigits:digits,maximumFractionDigits:digits});
const label = key => fields[key]?.[0] || key;
const valueLabel = (key,value) => fields[key]?.[1]?.[value] || String(value);
const statusLabel = {stable:'Stable',watch:'Surveillance',alert:'Alerte'};
let schema={}, sample={}, lastRow=null, drift=[], busy=false;
async function request(url, options){
  const r=await fetch(url,options);
  if(!r.ok){let detail;try{detail=(await r.json()).detail;}catch{detail=r.statusText;}throw Error(typeof detail==='string'?detail:'Requête refusée');}
  return r.json();
}
const post = (url,row) => request(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(row)});
function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n;}
function showError(error){$('error').textContent=error.message||String(error);$('error').hidden=false;}
function clearError(){$('error').hidden=true;}
function buildForm(){
  for(const [title,keys] of groups){
    const section=el('section','form-section');section.append(el('h3','',title));
    const grid=el('div','field-grid');
    for(const key of keys){
      const spec=schema[key];if(!spec)continue;
      const wrap=el('label','field');wrap.append(el('span','',label(key)));
      let control;
      if(spec.type==='number'){
        control=el('input');control.type='number';control.min=spec.min;control.max=spec.max;control.step='1';
      }else{
        control=el('select');for(const item of spec.choices){const option=el('option','',valueLabel(key,item));option.value=item;control.append(option);}
      }
      control.name=key;control.required=true;wrap.append(control);
      if(spec.type==='number')wrap.append(el('small','',`${spec.min} – ${spec.max}`));
      grid.append(wrap);
    }
    section.append(grid);$('fields').append(section);
  }
  loadSample();$('submit').disabled=false;
}
function loadSample(){if(busy)return;for(const [key,value] of Object.entries(sample)){const control=$('credit-form').elements.namedItem(key);if(control)control.value=value;}}
function readForm(){const row=Object.fromEntries(new FormData($('credit-form')));for(const key of Object.keys(row))if(schema[key].type==='number')row[key]=Number(row[key]);return row;}
function clearResult(){
  lastRow=null;$('score').textContent='—';$('ring').style.setProperty('--pct',0);$('risk-marker').hidden=true;
  $('risk-label').textContent='En attente';$('risk-label').className='tag';$('classification').textContent='Non calculée';
  $('score-note').textContent='Modifiez les paramètres du dossier, puis lancez une analyse.';
  $('factors').className='empty';$('factors').textContent='Les contributions apparaîtront ici après l’analyse.';
  $('all-details').hidden=true;$('all-details').open=false;$('all-factors').replaceChildren();
  $('summary').textContent='Disponible après une prédiction.';$('genai').disabled=true;
}
function drawFactors(container,items){
  container.replaceChildren();container.className='';
  const max=Math.max(.01,...items.map(x=>Math.abs(x.shap)));
  for(const item of items){
    const factor=el('div','factor'),head=el('div','factor-head');
    const sign=item.shap>0?'positive':item.shap<0?'negative':'';
    head.append(el('span','',label(item.feature)),el('span','factor-value '+sign,(item.shap>0?'+':'')+fmt(item.shap,3)));
    factor.append(head,el('small','',valueLabel(item.feature,item.value)));
    const track=el('div','diverging'),bar=el('span',item.shap>=0?'red':'green');
    const width=Math.abs(item.shap)/max*48;bar.style.width=width+'%';bar.style.left=(item.shap>=0?50:50-width)+'%';track.append(bar);factor.append(track);container.append(factor);
  }
}
function renderPrediction(p,row){
  lastRow={...row};const pct=p.probability_default*100;
  $('score').textContent=fmt(pct,1)+' %';$('ring').style.setProperty('--pct',pct);$('ring').style.setProperty('--score-color',p.prediction?'#b74e47':'#187c68');
  $('risk-marker').hidden=false;$('risk-marker').style.left=pct+'%';
  $('risk-label').textContent=p.prediction?'Au-dessus du seuil':'Sous le seuil';$('risk-label').className='tag '+(p.prediction?'alert':'stable');
  $('classification').textContent=p.prediction?'Mauvais crédit':'Bon crédit';
  $('score-note').textContent='Estimation du modèle, non une décision bancaire. Les contributions SHAP sont additives en log-odds et ne démontrent pas de causalité.';
  if(Object.keys(row).some(k=>readForm()[k]!==row[k]))$('score-note').textContent='Le formulaire a changé. Relancez l’analyse pour actualiser les résultats.';
  drawFactors($('factors'),p.top_factors);
  drawFactors($('all-factors'),Object.entries(p.all_contributions).map(([feature,shap])=>({feature,shap,value:row[feature]})));
  $('all-details').hidden=false;$('genai').disabled=Object.keys(row).some(k=>readForm()[k]!==row[k]);$('summary').textContent='Sélectionnez « Générer une synthèse » pour obtenir une reformulation des facteurs.';
}
$('credit-form').addEventListener('submit',async event=>{
  event.preventDefault();if(busy)return;clearError();busy=true;$('submit').disabled=true;$('submit').textContent='Analyse en cours…';
  const row=readForm();$('load-sample').disabled=true;$('reset').disabled=true;
  try{renderPrediction(await post('/predict',row),row);}catch(error){showError(error);}
  finally{busy=false;$('load-sample').disabled=false;$('reset').disabled=false;$('submit').disabled=false;$('submit').textContent='Analyser le risque →';}
});
$('load-sample').onclick=()=>{loadSample();clearResult();clearError();};
$('reset').onclick=()=>{loadSample();clearResult();clearError();};
$('credit-form').addEventListener('input',()=>{if(lastRow){$('score-note').textContent='Le formulaire a changé. Relancez l’analyse pour actualiser les résultats.';$('genai').disabled=true;}});
$('genai').onclick=async()=>{
  if(!lastRow)return;const row=lastRow;$('genai').disabled=true;$('summary').textContent='Génération…';
  try{const result=await post('/explain-text',row);if(lastRow===row){$('summary').textContent=(result.explanation.mode==='template'?('Le modèle estime le risque à '+fmt(result.prediction.probability_default*100,1)+' %. '+result.prediction.top_factors.map(f=>label(f.feature)+' : '+(f.shap>0?'augmente':f.shap<0?'réduit':'ne modifie pas')+' le risque ('+(f.shap>0?'+':'')+fmt(f.shap,3)+')').join(' ; ')+'.'):result.explanation.text)+(result.explanation.warning?'\n'+result.explanation.warning:'\nSynthèse déterministe des contributions SHAP.');}}
  catch(error){showError(error);$('summary').textContent='Synthèse indisponible.';}
  finally{$('genai').disabled=!lastRow||Object.keys(lastRow).some(k=>readForm()[k]!==lastRow[k]);}
};
function renderMetrics(m){
  for(const [key,title,format] of [['accuracy','Exactitude',v=>fmt(v*100,1)+' %'],['roc_auc','ROC AUC',v=>fmt(v,3)],['pr_auc','Average precision',v=>fmt(v,3)],['brier','Score Brier',v=>fmt(v,3)]]){
    const card=el('div','metric');card.append(el('span','',title),el('strong','',format(m[key])));$('metrics').append(card);
  }
  const t=el('table'),body=el('tbody');
  for(const line of [['Réel / prédit','Bon crédit','Mauvais crédit'],['Bon crédit',...m.confusion_matrix[0]],['Mauvais crédit',...m.confusion_matrix[1]]]){
    const tr=el('tr');line.forEach((v,i)=>tr.append(el(line===undefined||i===0?'th':'td','',String(v))));body.append(tr);
  }t.append(body);$('confusion').append(t);
}
function statusPill(s){return el('span','status '+s,statusLabel[s]||s);}
function tableRows(target,entries){
  target.replaceChildren();
  for(const x of entries){const tr=el('tr');const state=el('td');state.append(statusPill(x.status));tr.append(el('td','',label(x.feature)),el('td','',fmt(x.psi,3)),state);target.append(tr);}
}
function renderDrift(){
  const rows=drift.filter(x=>x.scenario===$('scenario').value).sort((a,b)=>b.psi-a.psi);
  $('drift-counts').replaceChildren();
  for(const s of Object.keys(statusLabel))$('drift-counts').append(el('span','status '+s,rows.filter(x=>x.status===s).length+' '+statusLabel[s]));
  tableRows($('drift-rows'),rows);
}
$('scenario').onchange=renderDrift;
async function refreshLive(){
  const target=$('live');target.textContent='Chargement…';
  try{
    const r=await request('/monitoring/live');target.replaceChildren();
    if(r.status==='insufficient_data'){target.className='empty';target.textContent=r.count+' / '+r.minimum+' prédictions reçues. Une fenêtre suffisante est nécessaire pour estimer le PSI.';}
    else{target.className='';target.append(el('p','muted',r.count+' prédictions dans la fenêtre courante'));const table=el('table'),body=el('tbody');tableRows(body,r.features);table.append(body);target.append(table);}
  }catch(error){target.className='empty';target.textContent=error.message;}
}
$('refresh').onclick=refreshLive;
function navigate(view){
  if(!['analysis','model','monitor'].includes(view))view='analysis';
  document.querySelectorAll('.view').forEach(section=>section.hidden=section.id!==view);
  document.querySelectorAll('[data-view]').forEach(button=>{const active=button.dataset.view===view;button.classList.toggle('active',active);if(active)button.setAttribute('aria-current','page');else button.removeAttribute('aria-current');});
  $('crumb').textContent={analysis:'Analyse de crédit',model:'Performance & SHAP',monitor:'Monitoring'}[view];
  if(view==='monitor')refreshLive();
}
document.querySelectorAll('[data-view]').forEach(button=>button.onclick=()=>{location.hash=button.dataset.view;});
window.addEventListener('hashchange',()=>navigate(location.hash.slice(1)));
async function init(){
  navigate(location.hash.slice(1));
  const host=location.hostname.replace(/-8000(?=\.)/,'-5000');
  if(host!==location.hostname)$('mlflow-link').href=location.protocol+'//'+host;
  try{
    const [h,s,example,m,d]=await Promise.all([request('/health'),request('/schema'),request('/sample'),request('/results/metrics.json'),request('/results/drift.json')]);
    schema=s;sample=example;drift=d;buildForm();renderMetrics(m);renderDrift();
    $('health').textContent='Modèle opérationnel';$('health-dot').className='ok';$('version').textContent='Run '+h.model_version.slice(0,8);
  }catch(error){$('health').textContent='Service indisponible';$('health-dot').className='bad';showError(error);}
}
init();
