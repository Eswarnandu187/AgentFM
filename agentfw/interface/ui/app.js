'use strict';
const $ = id => document.getElementById(id);
const escapeText = v => String(v ?? '').replace(/[&<>"']/g, c => ({
  '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'
}[c]));
const h = escapeText;
const human = x => String(x || '').replaceAll('_',' ').replace(/^./, c => c.toUpperCase());
const fmt = n => Number(n || 0).toLocaleString('en-US');
const compact = n => n >= 10000 ? (n/1000).toFixed(1)+'k' : fmt(n);
const dateTime = v => v ? new Date(v).toLocaleString('en-GB',{day:'numeric',month:'short',hour:'2-digit',minute:'2-digit'}) : '—';
const clock = v => v ? new Date(v).toLocaleTimeString('en-GB') : '—';
const parse = (v, fallback={}) => {try{return JSON.parse(v) ?? fallback}catch{return fallback}};
const pretty = v => '<pre>'+h(typeof v==='string' ? v : JSON.stringify(v,null,2))+'</pre>';
const sum = (a,k) => a.reduce((n,r)=>n+(r[k]||0),0);
const shortModel = id => (id||'').split('/').pop();
const duration = ms => {
  const s=Math.max(0,Math.floor(ms/1000));
  return (s>=3600?Math.floor(s/3600)+'h ':'')+(s>=60?Math.floor(s/60)%60+'m ':'')+(s%60)+'s';
};
const paths = {
  grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  play:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M10 8l6 4-6 4z',
  tasks:'M20 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h10M8 11l4 4 9-11',
  pulse:'M2 12h5l3-9 4 18 3-9h5',
  shield:'M12 2l9 4v6q-1 7-9 10-8-3-9-10V6zM8 12l3 3 5-6',
  layers:'M12 2 1.5 7.5 12 13l10.5-5.5zM2 12l10 5.5L22 12M2 16.5 12 22l10-5.5',
  folder:'M2 6a2 2 0 0 1 2-2h5l3 3h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2z',
  code:'M7 7l-5 5 5 5M17 7l5 5-5 5M14 4l-4 16',
  plan:'M9 3h6v4H9zM8 5H5v16h14V5h-3M9 12h6M9 16h4',
  chart:'M4 20V10M10 20V4M16 20v-7M22 20V7',
  idea:'M9 18q0-3-2-5a7 7 0 1 1 10 0q-2 2-2 5zM10 22h4',
  system:'M3 4h18v13H3zM12 17v4M8 21h8M7 8l2 2-2 2M12 13h4',
  cpu:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3',
  tokens:'M12 3C0 3 0 10 12 10s12-7 0-7M3 7v10c0 5 18 5 18 0V7M3 12c0 5 18 5 18 0',
  tool:'M21 6a6 6 0 0 1-8 8L6 21a2.2 2.2 0 0 1-3-3l7-7a6 6 0 0 1 8-8l-4 4 3 3z',
  right:'M9 6l6 6-6 6', down:'M6 9l6 6 6-6', plus:'M5 12h14M12 5v14',
  arrow:'M4 12h16M14 6l6 6-6 6', panel:'M3 4h18v16H3zM9 4v16',
  refresh:'M21 10A9 9 0 1 0 20 17M21 4v6h-6',
  moon:'M21 14A9 9 0 0 1 10 3a9.5 9.5 0 1 0 11 11z',
  sun:'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1 1M18 18l1 1M5 19l1-1M18 6l1-1',
  check:'M5 12l5 5L20 6', done:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M8 12l3 3 5-6',
  clock:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 6v6l4 2',
  search:'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0M15 15l6 6',
  branch:'M3 15h6v6H3zM15 15h6v6h-6zM9 3h6v6H9zM12 9v3M6 15v-3h12v3',
  flag:'M5 22V4q4-3 8-1t8 0v11q-4 2-8 0t-8 1',
  bolt:'M14 2 4 14h7l-1 8 10-12h-7z',
  error:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 7v6M12 17h.01',
  file:'M5 2h9l5 5v15H5zM14 2v6h5M9 13h6M9 17h4',
  user:'M16 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0M4 21v-2a6 6 0 0 1 6-6h4a6 6 0 0 1 6 6v2',
  box:'M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10',
  pencil:'M15 5l4 4M4 16 17 3a2.83 2.83 0 0 1 4 4L8 20l-5 1z',
  pause:'M8 5v14M16 5v14', x:'M5 5l14 14M19 5 5 19'
};
function icon(name,size=18) {
  return '<svg aria-hidden="true" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[name]+'"/></svg>';
}
const tileIcon=(name,color='blue',size=18)=>'<span class="glyph '+color+'">'+icon(name,size)+'</span>';
const button=(action,content,cls='',value='',label='')=>'<button class="'+cls+'" data-action="'+action+'" data-value="'+h(value)+'"'+(label?' aria-label="'+h(label)+'" title="'+h(label)+'"':'')+'>'+content+'</button>';
const link=(target,label)=>button('nav',label+icon('arrow',15),'link',target);
const colors={done:'green',ok:'green',completed:'green',accepted:'green',approved:'green',failed:'red',error:'red',denied:'red',rejected:'red',blocked:'red',incomplete:'orange',stale:'orange',awaiting_approval:'orange',awaiting_capacity:'orange',needs_input:'orange',running:'blue',planning:'blue',verifying:'purple',ready:'blue',queued:'blue'};
const badge=s=>'<span class="badge '+(colors[s]||'gray')+'"><i></i>'+h(human(s==='done'?'completed':s))+'</span>';
const empty=(msg,glyph='layers')=>'<div class="empty">'+tileIcon(glyph,'gray',22)+'<div>'+h(msg)+'</div></div>';
const panel=(title,body,extra='',cls='')=>'<section class="card '+cls+'"><div class="spread cap"><h2>'+title+'</h2>'+extra+'</div>'+body+'</section>';
const table=(labels,rows,fallback='No records yet.')=> rows.length?'<div class="scroll"><table><thead><tr>'+labels.map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody></table></div>':empty(fallback);
const opts=(items,selected)=>items.map(([value,label])=>'<option value="'+h(value)+'" '+(value===selected?'selected':'')+'>'+h(label)+'</option>').join('');
const input=(id,placeholder)=>'<input id="'+id+'" placeholder="'+h(placeholder)+'" aria-label="'+h(placeholder)+'">';
const pages={overview:['Dashboard','grid'],runs:['Runs','play'],tasks:['Tasks','tasks'],activity:['Activity','pulse'],approvals:['Approvals','shield'],plan:['Research & plan','plan'],usage:['Model usage','chart'],knowledge:['Knowledge','idea'],files:['Files','folder'],code:['Code graph','code'],system:['System','system']};
const groups=[['Monitor','overview','runs','tasks','activity','approvals'],['Intelligence','plan','usage','knowledge'],['Workspace','files','code','system']];
const query=new URLSearchParams(location.search);
if(query.has('token')){
  sessionStorage.setItem('agentfw_token',query.get('token'));
  history.replaceState(null,'','/');
}
const token=sessionStorage.getItem('agentfw_token')||'';
let projects=[],multi=false,workspace='',page='overview',runId='',overview={runs:[],approvals:[]},data=null;
let projectLabels=new Map(),canRename=false;
const projectTitle=(folder=workspace)=>projectLabels.get(folder)||folder;
function projectOption(folder){
  const name=projectTitle(folder);
  const duplicate=projects.some(p=>p!==folder&&projectTitle(p).toLowerCase()===name.toLowerCase());
  return [folder,duplicate?name+' ('+folder+')':name];
}
let events=[], paused=false, epoch=0, loading=false, queryText='', category='', extras={}, toastTimer;
const current=()=>overview.runs.find(r=>r.id===runId);
const state=r=>r.stale?'stale':r.status;
const running=r=>r && !r.stale && ['running','planning','queued'].includes(r.status);
const busy=()=>overview.runs.some(r=>r.live||running(r));
const taskById=id=>data?.tasks.find(t=>t.id===id);
function set(id,html){
  const target=$(id);
  if(target._html!==html){target.innerHTML=html;target._html=html}
}
async function api(path,body){
  const response=await fetch('/api/'+path,{
    method:body?'POST':'GET',body:body?JSON.stringify(body):undefined,
    headers:{'X-Agentfw-Token':token,'Content-Type':'application/json','X-Agentfw-Project':encodeURIComponent(workspace)}
  });
  const result=await response.json();
  if(!response.ok)throw Error(result.error||'Request failed');
  return result;
}
function toast(text){
  $('toast').hidden=false;
  $('toast').textContent=text;
  clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>$('toast').hidden=true,3500);
}
function frame(){
  const label=pages[page][0];
  document.title=[projectTitle(),label,'AgentFW'].filter(Boolean).join(' · ');
  set('workspace','<div class="select project"><select aria-label="Project" title="'+h(projectTitle())+'" id="project">'+
      opts([...projects.map(projectOption),...(multi?[['+','+ New project']]:[])],workspace)+
      '</select>'+icon('down',15)+'</div>'+
      (workspace&&canRename?button('rename',icon('pencil',16),'icon','','Rename project'):''));
  set('nav',groups.map(([title,...items])=>'<div class="navTitle">'+title+'</div>'+items.map(k=>{
    const [text,glyph]=pages[k];
    const count=k==='approvals'?overview.approvals.length:k==='runs'?overview.runs.filter(running).length:0;
    return button('nav',icon(glyph)+text+(count?'<b>'+count+'</b>':''),page===k?'active':'',k);
  }).join('')).join(''));
  set('sidebarFoot',icon('system')+'<span><strong>Local session</strong><small>'+h(overview.sandbox==='docker'?'Docker sandbox':'Local sandbox')+'</small></span>');
  set('breadcrumb',button('menu',icon('panel',19),'icon','','Toggle sidebar')+'<div class="divider"></div><span class="crumb" title="'+h(workspace)+'">'+h(projectTitle()||'Workspace')+'</span>'+icon('right',14)+'<b>'+label+'</b>');
  set('actions',button('refresh',icon('refresh'),'icon','','Refresh dashboard')+button('theme',icon(document.documentElement.dataset.theme==='dark'?'sun':'moon'),'icon','','Switch color theme'));
  const picker=overview.runs.length && ['overview','tasks','activity','usage','plan'].includes(page)?
    '<div class="select">'+icon('layers',16)+'<select aria-label="Select run" id="runPick">'+opts(overview.runs.map(r=>[r.id,'Run #'+r.number+' · '+dateTime(r.created_at)]),runId)+'</select>'+icon('down',15)+'</div>':'';
  set('heading','<h1>'+label+'</h1><div class="inline buttons">'+picker+
      (workspace?button('new',icon('plus',17)+'New run','primary'):multi?button('create','New project','primary'):'')+'</div>');
  const r=current();
  let banner='';
  if(overview.approvals.length && page!=='approvals'){
    banner='<div class="alert spread">Pending approvals ('+overview.approvals.length+')'+link('approvals','Review')+'</div>';
  }
  if(r && page==='overview'){
    const reason=parse(data?.outcome).reason;
    if(!running(r) && state(r)!=='completed'){
      banner+='<div class="alert spread"><div>'+h(r.stale?'No activity for 10 minutes or more. Check for another running process before continuing.':reason||'Review this run’s tasks and activity for details.')+'</div>'+runAction(r)+'</div>';
    }
    if(running(r) && data){
      const last=data.events[0];
      const active=data.pending.map(p=>{
        const t=taskById(p.task_id), agent=p.agent==='worker'?t?.assigned_agent||p.agent:p.agent;
        const operation=p.model?'Requesting '+shortModel(p.model):'Running '+(parse(p.detail).tool||'tool').split('@')[0];
        return '<div class="liveRow"><b>'+h(human(agent))+'</b><span>'+h(operation)+'</span><span class="hint">'+
          h(t?.title||'')+'</span><time>'+duration(Date.now()-Date.parse(p.at))+'</time></div>';
      }).join('');
      banner+=active?'<section class="card activeWork"><h2><i></i>Live agents</h2>'+active+'</section>':
        '<div class="alert live"><i></i>'+h(last?describe(last)[0]:'Starting run…')+'</div>';
    }
  }
  set('banner',banner);
}
function runAction(r){
  if(r.status==='awaiting_approval' && overview.approvals.some(a=>a.run_id===r.id))return link('approvals','Review');
  if(running(r))return '';
  const resume=r.total && (r.stale||r.status==='awaiting_approval'||(r.status==='incomplete' && data?.run.id===r.id && data.tasks.some(t=>['ready','awaiting_capacity','awaiting_approval','running','verifying'].includes(t.state)) ));
  return button(resume?'resume':'again',icon('play',15)+(resume?'Resume':'Run again'),'outline',r.id);
}


// All charts use the same twelve equal intervals within the selected run.
function spark(rows,key,tone){
  const start=Date.parse(data.run.created_at), end=Date.parse(data.run.finished_at||data.events[0]?.at)||Date.now();
  const bins=Array(12).fill(0);
  for(const r of rows){
    const i=Math.min(11,Math.max(0,Math.floor((Date.parse(r.at)-start)*12/Math.max(end-start,1))));
    bins[i]+=key?key(r):1;
  }
  const max=Math.max(1,...bins);
  const pts=bins.map((n,i)=>[i*9,31-28*n/max]);
  let d='M'+pts[0].join(' ');
  for(let i=1;i<pts.length;i++){
    const [x,y]=pts[i],prev=pts[i-1][1];
    d+=' C'+(x-4)+' '+prev+' '+(x-5)+' '+y+' '+x+' '+y;
  }
  return '<svg class="spark '+tone+'" role="img" aria-label="Activity over the run" viewBox="0 0 100 38"><title>Per interval: '+bins.join(', ')+'</title><defs><linearGradient id="g'+tone+'" x1="0" y1="0" x2="0" y2="1"><stop stop-color="currentColor" stop-opacity=".23"/><stop offset="1" stop-color="currentColor" stop-opacity=".01"/></linearGradient></defs><path d="'+d+' V38 H0Z" fill="url(#g'+tone+')"/><path d="'+d+'" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round"/></svg>';
}
function kpis(){
  const m=data.metrics, calls=data.calls.filter(x=>!x.cached), tools=data.tools;
  const metric=(title,value,extra,note,ico,tone,plot,target)=>button(target==='tools'?'tools':'nav',
    '<span class="inline">'+tileIcon(ico,tone)+title+'</span><span class="metricValue">'+value+
    '<small>'+extra+'</small></span><span class="hint">'+note+'</span>'+plot,'card metric',target);
  return '<div class="metrics">'+
    metric('Tasks completed',m.tasks_done,' / '+m.tasks_total, (m.tasks_total?Math.round(m.tasks_done/m.tasks_total*100)+'% complete':'Awaiting plan'),
      'tasks','blue',spark(data.transitions.filter(t=>t.to_state==='done'),null,'blue'),'tasks')+
    metric('Model calls',fmt(calls.length),'',fmt(m.cache_hits)+' cache hits','cpu','purple',spark(calls,null,'purple'),'usage')+
    metric('Tokens used',compact(m.tokens_in+m.tokens_out),'',compact(m.tokens_in)+' in · '+compact(m.tokens_out)+' out',
      'tokens','teal',spark(calls,r=>r.input_tokens+r.output_tokens,'teal'),'usage')+
    metric('Tool calls',fmt(tools.length),'',fmt(tools.filter(t=>t.ok).length)+' successful','tool','orange',spark(tools,null,'orange'),'tools')+'</div>';
}
function pipeline(){
  const r=current(), stages=data.stages, m=data.metrics;
  const found=fn=>stages.filter(fn).pop();
  const action=(...names)=>found(x=>names.includes(x.action));
  const steps=[
    ['Requirements','plan','blue',action('requirements')],
    ['Research','search','purple',action('research')],
    ['Planning','branch','blue',action('plan')],
    ['Plan review','shield','teal',action('plan_review','plan_invalid')],
    ['Build','code','purple',action('work','build_batch')],
    ['Verification','tasks','orange',action('verification','integration_check')],
    ['Delivery','flag','green',action('run_finished','run_error')]
  ];
  const done=r.status==='completed', all=m.tasks_total>0 && m.tasks_total===m.tasks_done;
  const last=data.events[0], agent=data.pending[0]?.agent||last?.agent;
  const atBuild=m.tasks_total>0;
  const active=atBuild?(all?6:data.tasks.some(t=>t.state==='verifying')?5:4):
    ({requirements:0,researcher:1,planner:2,evaluator:3}[agent]??Math.min(3,steps.slice(0,4).findLastIndex(s=>s[3])+1));
  const old=!steps[1][3] && !steps[3][3] && action('plan') && !action('model_requested');
  const visible=steps.filter((s,i)=>!old||![1,3].includes(i));
  const journey=visible.map(step=>{
    const [name,ico,tone,ev]=step,i=steps.indexOf(step);
    let status=ev && ['ok','completed'].includes(ev.status)?'done':ev?'failed':'pending';
    if(i===4||i===5)status=all?'done':done&&ev?'done':ev&&ev.status==='failed'?'failed':'pending';
    if(i===6 && !done)status=r.status==='failed'?'failed':'pending';
    if(i===active && !done)status=running(r)?'running':r.stale?'stale':r.status==='failed'?'failed':'incomplete';
    const sub=status==='done'?clock(ev?.last_at):human(status);
    return '<div class="step '+status+'"><span class="stageIcon '+(status==='pending'?'gray':tone)+'">'+icon(ico,21)+
      (status==='done'?'<span class="tick">'+icon('check',11)+'</span>':'')+'</span><b>'+name+'</b><small>'+sub+'</small></div>';
  }).join('');
  const elapsed=(r.finished_at?Date.parse(r.finished_at):running(r)?Date.now():Date.parse(r.last_event))-Date.parse(r.created_at);
  return '<section class="card flow"><div class="spread"><div class="inline"><h2>Run progress</h2>'+badge(state(r))+
    '</div><div class="inline hint">'+icon('clock',15)+'<span id="duration">'+duration(elapsed)+'</span><span class="divider"></span>'+
    button('details','View details'+icon('right',14),'link')+'</div></div>'+
    button('details',h(r.objective),'objective')+'<div class="pipeline">'+journey+'</div></section>';
}
function taskTable(tasks,full=false){
  const rows=tasks.map(t=>{
    const worker=t.assigned_agent;
    return '<tr><td>'+button('task',icon(t.kind==='test'?'shield':'code',16)+'<span>'+h(t.title)+'</span>','name',t.id)+'</td>'+
      '<td><span class="worker">'+h(worker?human(worker.replace('-',' ')):'Unassigned')+'</span></td>'+
      (full?'<td>'+h(human(t.effort||'—'))+'</td>':'')+'<td>'+fmt(t.attempts.length)+'</td><td>'+badge(t.state)+'</td></tr>';
  });
  return table(['Task','Agent',...(full?['Effort']:[]),'Attempts','Status'],rows,'No matching tasks yet.');
}
function describe(e){
  const d=parse(e.detail), fail=['error','failed','blocked','denied','needs_input','nonzero_exit'].includes(e.status);
  const task=taskById(e.task_id)?.title, tool=(d.tool||'').split('@')[0];
  const role=human(e.agent||'system');
  const items={
    run_started:['Run started','play','blue'],run_resumed:['Run resumed','play','blue'],
    run_finished:['Run '+human(e.status).toLowerCase(),'done','green'],
    assign:[role+' assigned','user','blue'],code_indexed:['Code indexed','code','purple'],
    task_created:['Task created','tasks','blue'],work:[fail?'Worker reported an issue':'Worker finished','code','purple'],
    transition:['Task '+human(d.to==='done'?'completed':d.to).toLowerCase(),d.to==='done'?'done':'arrow',d.to==='done'?'green':'blue'],
    verification:['Verification '+(fail?'failed':'passed'),'shield','teal'],
    integration_check:['Integration check '+(fail?'failed':'passed'),'shield','teal'],
    tool_started:[human(tool)+' started','tool','orange'],tool_call:[human(tool)+(fail?' failed':''),'tool','orange'],
    model_requested:[role+' requesting model','cpu','purple'],
    model_call:[fail?'Model request failed':d.cached?'Cached response':'Model responded','cpu','purple'],
    plan:['Plan generated','branch','blue'],research:['Research finished','search','purple'],
    plan_review:[fail?'Plan needs revision':'Plan approved','shield','teal'],
    supervision:['Supervisor review','shield','purple'],build_batch:['Build batch started','layers','blue']
  };
  const [title,ico,color]=items[e.action]||[human(e.action),'pulse','blue'];
  const sub=e.model?role+' · '+shortModel(e.model):e.action==='run_finished'?data.metrics.tasks_done+' of '+data.metrics.tasks_total+' tasks completed':
    d.error||task||d.reason||d.summary||role;
  return [title,fail?'error':ico,fail?'red':color,sub];
}
function feed(list,full=false){
  if(!list.length)return empty('No matching activity yet.','pulse');
  return '<div class="feed">'+list.map(e=>{
    const [title,ico,tone,sub]=describe(e);
    return button('event',tileIcon(ico,tone,15)+'<span class="entry"><b>'+h(title)+'</b><small>'+h(sub)+'</small></span>'+
      (full?'<span class="hint">'+h(e.agent)+'</span>':'')+'<time>'+clock(e.at)+'</time>','event',e.n);
  }).join('')+'</div>';
}
function dashboard(){
  const ts=[...data.tasks].sort((a,b)=>Number(['running','verifying'].includes(b.state))-Number(['running','verifying'].includes(a.state)));
  const history=data.events.filter(e=>!['assign','model_requested','tool_started'].includes(e.action));
  let feedback=data.coordination.guidance;
  return kpis()+pipeline()+'<div class="split"><div class="stack">'+
    panel('Tasks <span class="count">'+ts.length+'</span>',taskTable(ts.slice(0,6)),link('tasks','View all'),'tasks')+
    (feedback?panel('Supervisor', '<div class="pad"><strong>'+h(data.coordination.supervisor)+'</strong><p>'+h(feedback)+'</p></div>',link('plan','View plan')):'')+
    '</div>'+panel('Recent activity',feed(history.slice(0,6)),link('activity','View all'))+'</div>';
}
function runTable(){
  const runs=overview.runs;
  const counts=[['Total runs',runs.length],['Active',runs.filter(running).length],['Completed',runs.filter(r=>r.status==='completed').length],['Needs attention',runs.filter(r=>!running(r)&&r.status!=='completed').length]];
  return stats(counts)+panel('Run history',table(['Run','Started','Tasks','Status',''],runs.map(r=>'<tr><td>'+
    button('openRun','<b>#'+r.number+'</b><span class="cut">'+h(r.objective)+'</span>','name',r.id)+
    '</td><td>'+dateTime(r.created_at)+'</td><td>'+r.done+' / '+r.total+'</td><td>'+badge(state(r))+'</td><td>'+
    button('openRun',icon('right',16),'icon',r.id,'Open run')+'</td></tr>'),'No runs in this workspace.'));
}
function stats(entries){
  return '<div class="metrics">'+entries.map(([label,value])=>'<div class="card stat"><span class="hint">'+h(label)+'</span><b>'+h(value)+'</b></div>').join('')+'</div>';
}
function filterBar(items){
  set('filters','<div class="inline search">'+input('filter','Search '+pages[page][0].toLowerCase()+'…')+(items?'<select aria-label="Filter" id="category">'+opts([['','All'],...items],category)+'</select>':'')+'</div>');
  if($('filter').value!==queryText)$('filter').value=queryText;
}
function matches(...fields){return fields.join(' ').toLowerCase().includes(queryText.toLowerCase())}
function taskPage(){
  filterBar([...new Set(data.tasks.map(t=>t.state))].map(k=>[k,human(k==='done'?'completed':k)]));
  const tasks=data.tasks.filter(t=>(!category||t.state===category)&&matches(t.title,t.assigned_agent,t.objective,t.files));
  return panel('Task breakdown',taskTable(tasks,true),'<span class="hint">Select a task for evidence and retries</span>')+
    panel('Verification history',checks(data.checks.filter(c=>['verification','integration_check'].includes(c.action)&&tasks.some(t=>t.id===c.task_id))));
}
function checks(list){
  return list.length?'<div class="pad">'+list.map(c=>'<details><summary>'+badge(c.status)+' '+h(human(c.action))+' · '+clock(c.at)+'</summary>'+pretty(parse(c.detail,c.detail))+'</details>').join('')+'</div>':empty('No checks recorded yet.','shield');
}
function activityPage(){
  filterBar([['failed','Issues'],['model','Models'],['tool','Tools'],['task','Tasks'],['review','Reviews']]);
  const list=events.filter(e=>matches(e.agent,e.model,e.action,e.detail,taskById(e.task_id)?.title)&&(!category||
    ({failed:!['ok','completed'].includes(e.status),model:e.action.startsWith('model'),tool:e.action.startsWith('tool_'),
      task:['transition','task_created','work','assign'].includes(e.action),review:['supervision','verification','plan_review','integration_check'].includes(e.action)})[category]));
  return panel('Event log <span class="count">'+list.length+'</span>',feed(list,true),button('pause',icon(paused?'play':'pause',14)+(paused?'Resume feed':'Pause feed'),'outline'));
}

function usagePage(){
  const rows=category==='all'?extras.usage:data.usage;
  const total=sum(rows,'input')+sum(rows,'output');
  const groups={};
  for(const row of rows){
    const m=groups[row.model_id]??={calls:0,input:0,output:0,errors:0,hits:0};
    for(const key of Object.keys(m))m[key]+=row[key];
  }
  return stats([['Requests',fmt(sum(rows,'calls'))],['Input tokens',fmt(sum(rows,'input'))],['Output tokens',fmt(sum(rows,'output'))],['Failed requests',sum(rows,'errors')]])+
    panel('Token distribution','<div class="pad">'+(Object.entries(groups).map(([name,m])=>{
      const pct=100*(m.input+m.output)/(total||1);
      return '<div class="spread"><b>'+h(name)+'</b><span>'+fmt(m.input+m.output)+' · '+pct.toFixed(1)+'%</span></div><div class="bar"><i style="width:'+pct+'%"></i></div>';
    }).join('')||empty('No model usage yet.'))+'</div>',
      '<select id="category" aria-label="Usage scope">'+opts([['','Selected run'],['all','All runs']],category)+'</select>')+
    panel('Usage by role',table(['Role','Model','Calls','Cache hits','Errors','Avg latency','Tokens'],rows.map(r=>'<tr><td>'+h(human(r.component))+'</td><td>'+h(shortModel(r.model_id))+'</td><td>'+fmt(r.calls)+'</td><td>'+fmt(r.hits)+'</td><td>'+fmt(r.errors)+'</td><td>'+(r.latency_ms===null?'—':duration(r.latency_ms))+'</td><td>'+fmt(r.input+r.output)+'</td></tr>')))+
    (category?'':panel('Model request history',table(['Time','Role','Model','Duration','Result'],data.calls.map((r,i)=>'<tr><td>'+button('call',clock(r.at),'link',i)+'</td><td>'+h(r.component)+'</td><td>'+h(shortModel(r.model_id))+'</td><td>'+fmt(r.latency_ms)+' ms</td><td>'+badge(r.cached?'cached':r.ok?'ok':'failed')+'</td></tr>'))));
}
function textGroup(label,v){
  if(!v||(Array.isArray(v)&&!v.length))return '';
  const show=x=>h(typeof x==='string'?x:JSON.stringify(x));
  return '<div class="textGroup"><h3>'+label+'</h3>'+(Array.isArray(v)?'<ul>'+v.map(e=>'<li>'+show(e)+'</li>').join('')+'</ul>':'<p>'+show(v)+'</p>')+'</div>';
}
function planPage(){
  const c=data.coordination, req=data.requirements, p=c.plan||{};
  return panel('Objective','<div class="pad"><p>'+h(data.run.objective)+'</p>'+textGroup('Requirements',req.requirements)+textGroup('Assumptions',req.assumptions)+textGroup('Open questions',req.questions)+'</div>')+
    (c.research||[]).map(r=>panel('Research findings','<div class="pad"><b>'+h(r.question)+'</b>'+textGroup('Findings',r.findings)+textGroup('Alternatives',r.alternatives)+textGroup('Proposed experiment',r.experiment)+textGroup('Unknowns',r.unknowns)+textGroup('Contradictions',r.contradictions)+textGroup('Retrieved sources',r.sources)+textGroup('Unavailable sources',r.unavailable)+'</div>',badge('untested'))).join('')+
    panel('Implementation plan','<div class="pad">'+textGroup('Architecture',p.architecture)+textGroup('Tradeoffs',p.tradeoffs)+textGroup('Supervisor guidance',c.guidance)+'</div>'+
      table(['Task','Depends on','Acceptance criteria'],data.tasks.map(t=>'<tr><td>'+button('task',h(t.title),'link',t.id)+'</td><td>'+h(t.depends_on.map(d=>taskById(d)?.title||d).join(', ')||'Independent')+'</td><td>'+t.acceptance.map(a=>'<div>'+h(a.description)+'</div>').join('')+'</td></tr>'),'No plan recorded.'))+
    panel('Reviews and decisions',checks(data.checks.filter(c=>!['verification','integration_check'].includes(c.action))));
}
function toolTable(tools){
  return table(['Tool','Agent','Time','Duration','Result'],tools.map(t=>'<tr><td>'+button('tool',h(t.tool.split('@')[0]),'link',t.id)+'</td><td>'+h(t.requested_by)+'</td><td>'+clock(t.at)+'</td><td>'+fmt(t.duration_ms)+' ms</td><td>'+badge(t.ok?'ok':t.error_type||'failed')+'</td></tr>'));
}
function approvalPage(){
  return overview.approvals.map(a=>panel(h(a.tool),'<div class="pad"><b>'+h(overview.runs.find(r=>r.id===a.run_id)?.objective)+'</b>'+
    textGroup('Permissions',parse(a.permissions,[]))+pretty(parse(a.args,a.args))+'<div class="inline">'+button('allow','Approve','primary',a.id)+button('deny','Deny','outline',a.id)+'</div></div>',badge('awaiting_approval'))).join('')||panel('Pending approvals',empty('No actions are waiting for approval.','shield'));
}
function knowledgePage(){
  const rows=Object.entries(extras.learn).flatMap(([role,list])=>list.map(s=>'<tr><td>'+human(role)+'</td><td>'+h(s.model_id)+'</td><td>'+s.verified+'</td><td>'+s.rejected+'</td><td>'+s.score+'</td></tr>'));
  return panel('Model performance',table(['Role','Model','Verified','Rejected','Score'],rows))+
    panel('Improvement ideas',extras.ideas.length?extras.ideas.map(i=>'<div class="idea"><div class="spread"><b>'+h(i.title)+'</b>'+badge(i.status)+'</div><p>'+h(i.body)+'</p><div class="inline">'+button('accepted','Accept','outline',i.id)+button('rejected','Reject','outline',i.id)+'</div></div>').join(''):empty('No improvement ideas have been recorded.','idea'));
}
function filesPage(){
  filterBar();
  return panel('Workspace files',table(['File','Size'],extras.files.filter(f=>matches(f.path)).map(f=>'<tr><td>'+button('file',icon('file',16)+h(f.path),'name',f.path)+'</td><td>'+fmt(f.size)+' B</td></tr>')));
}
function codePage(){
  const g=extras.graph;
  return stats([['Graph nodes',g.nodes],['Relationships',g.edges]])+panel('Impact analysis',
    '<form id="impact" class="pad inline">'+input('symbol','Function or class name')+'<button class="primary">Analyze</button></form><div id="result"></div>')+
    panel('Possibly unused functions','<div class="pad">'+pretty(g.unused.join('\n')||'None detected')+'</div>');
}
function systemPage(){
  const env=extras.env;
  return panel('Runtime','<div class="pad">'+textGroup('Project',projectTitle())+textGroup('Workspace folder',workspace)+textGroup('Provider',overview.provider)+textGroup('Sandbox',overview.sandbox)+textGroup('Worker limit',String(overview.workers))+textGroup('NIM requests per minute',String(overview.rpm))+
    '<details><summary>Environment snapshot</summary>'+pretty(env)+'</details></div>',button('models','Check NIM models','outline'))+
    panel('Registered tools',table(['Tool','Permissions','Side effect','Status'],extras.tools.map(t=>'<tr><td>'+h(t.ref)+'</td><td>'+h(t.permissions.join(', '))+'</td><td>'+h(t.side_effect)+'</td><td>'+badge(t.status)+'</td></tr>')));
}
function render(){
  frame();
  if(!['tasks','activity','files'].includes(page))set('filters','');
  if(!workspace){
    set('page',panel('Getting started',empty('Create a project to keep your files and runs together.','folder')));
    return;
  }
  if(!data && ['overview','plan','tasks','usage','activity'].includes(page)){
    set('page',panel('Run progress',empty('Start your first run to track agents, checks and usage.','play'),button('new','New run','link')));
    return;
  }
  const views={overview:dashboard,runs:runTable,tasks:taskPage,activity:activityPage,plan:planPage,usage:usagePage,
    knowledge:knowledgePage,approvals:approvalPage,files:filesPage,code:codePage,system:systemPage};
  set('page',views[page]());
}
function dialog(title,body){
  $('dialogTitle').textContent=title;
  $('dialogBody').innerHTML=body;
  $('dialogError').textContent='';
  if(!$('modal').open)$('modal').showModal();
  $('modal').scrollTop=0;
}
function taskDialog(id){
  const t=taskById(id);
  const toolRows=data.tools.filter(a=>a.task_id===id);
  const models=[...new Set(data.calls.filter(a=>a.task_id===id).map(a=>a.model_id))];
  dialog(t.title,'<div class="inline">'+badge(t.state)+h(t.assigned_agent||'Unassigned')+'</div><p>'+h(t.objective)+'</p>'+
    textGroup('Files',t.files)+textGroup('Models',models)+textGroup('Dependencies',t.depends_on.map(k=>taskById(k)?.title||k))+
    textGroup('Checkpoint',t.checkpoint)+textGroup('Acceptance criteria',t.acceptance.map(c=>c.description+(c.check_ref?' · '+c.check_ref:'')))+
    '<h3>Attempts</h3>'+t.attempts.map(a=>'<p>'+badge(a.outcome==='success'?'ok':'failed')+' '+h(a.approach)+'</p>'+(a.error_signature?pretty(a.error_signature):'')).join('')+
    '<h3>State changes</h3>'+data.transitions.filter(x=>x.task_id===id).map(x=>'<p>'+clock(x.at)+' · '+h(human(x.to_state))+' · '+h(x.reason)+'</p>').join('')+
    '<h3>Verification</h3>'+checks(data.checks.filter(x=>x.task_id===id))+'<h3>Tool calls</h3>'+toolTable(toolRows));
}
function newRun(r){
  const models=[['','Automatic routing by task'],...(overview.nim_models||[]).map(id=>[id,id])];
  const providers=[['auto','Automatic routing'],['nim','NVIDIA NIM'],['ollama','Ollama · local'],['demo','Offline calculator demo']];
  dialog(r?'Run again':'New run','<form id="launch"><label>Objective<textarea id="goal" required minlength="5" rows="5" placeholder="What should the agents build or change?">'+h(r?.objective)+'</textarea></label>'+
    '<div class="pair"><label>Provider<select id="provider">'+opts(providers,r?.provider||overview.provider)+'</select></label>'+
    '<label>Parallel workers<input id="workers" type="number" min="1" max="16" value="'+overview.workers+'" required></label></div>'+
    (overview.nim_models?'<div id="nimSettings"><label>NIM model<select id="nimModel">'+opts(models,r?r.model:overview.model)+'</select></label><p class="hint" id="modelHint"></p></div>':
      '<p class="hint">Restart the dashboard after active runs finish to enable model selection.</p>')+
    '<p class="hint" id="runHint"></p><div class="spread"><span class="inline" title="'+h(workspace)+'">'+icon('folder',16)+h(projectOption(workspace)[1])+'</span><button class="primary" '+(busy()?'disabled':'')+'>'+icon('play',16)+'Start run</button></div></form>');
  providerHint();
}
function providerHint(){
  const demo=$('provider').value==='demo';
  if($('nimSettings')){
    $('nimSettings').hidden=$('provider').value!=='nim';
    $('modelHint').textContent=!overview.nim_models.length?'Set MINMAX_API_KEY or NVIDIA_API_KEY in .env and restart the dashboard.':
      $('nimModel').value?'Every role will use this model. Fallback is disabled.':'Agents can switch models when a request fails.';
  }
  const goal=$('goal');
  if(demo && !goal.readOnly){
    goal.dataset.previous=goal.value;
    goal.value='Build a small calculator module with add and divide functions, where divide raises ValueError on division by zero, with unit tests and a README.';
  }else if(!demo && goal.readOnly)goal.value=goal.dataset.previous||'';
  goal.readOnly=demo;
  $('launch').querySelector('button[type=submit],button.primary').disabled=busy()||($('provider').value==='nim'&&overview.nim_models?.length===0);
  $('runHint').textContent=busy()?'Wait for the current workspace run to finish.':demo?
    'This demo writes calc.py, test_calc.py and README.md in this workspace. Use an empty workspace to avoid replacing files.':
    'Agents can edit files and run commands using the '+overview.sandbox+' sandbox. '+($('provider').value==='ollama'?'Local inference requires Ollama.':'Hosted models may receive project context.');
}
function suggestedFolder(){
  const slug=$('projectName').value.normalize('NFKD').replace(/[\u0300-\u036f]/g,'').toLowerCase()
    .replace(/[^a-z0-9]+/g,'-').slice(0,63).replace(/^-|-$/g,'')||'project';
  return /^(con|prn|aux|nul|com[1-9]|lpt[1-9])$/.test(slug)?slug+'-project':slug;
}
function createDialog(rename=false){
  dialog(rename?'Rename project':'New project',
    '<form id="'+(rename?'renameProject':'createProject')+'"><label>Project name<input id="projectName" required maxlength="80" placeholder="Customer Portal" value="'+h(rename?projectTitle():'')+'"></label>'+
    (rename?'<p class="hint">Your folder <strong>'+h(workspace)+'</strong>, files and run history will stay in place.</p>':
    '<label>Workspace folder<input id="projectFolder" maxlength="63" placeholder="customer-portal"></label><p class="hint">We suggest a folder from your project name. You can edit it before creating the project.</p>')+
    '<button class="primary">'+(rename?'Save name':'Create project')+'</button></form>');
  $('projectName').focus();
  if(rename)$('projectName').select();
}

function report(err){
  const message=err.message||String(err);
  if($('modal').open)$('dialogError').textContent=message;
  else $('notice').textContent=message;
}
async function refresh(){
  if(loading || !workspace)return;
  loading=true;
  const version=epoch;
  try{
    const info=await api('dashboard');
    if(version!==epoch)return;
    const selected=info.runs.find(r=>r.id===runId)||info.runs[0];
    const id=selected?.id;
    const needData=!!id && (!data||data.run.id!==id||data.run.status!==selected.status||
      data.events[0]?.at!==selected.last_event||running(selected)||selected.live);
    const details=needData?await api('runs/'+id+'/dashboard'):data;
    if(version!==epoch)return;
    if(page==='activity' && id && !paused){
      const cursor=events[0]?.n||0;
      const chunk=await api('runs/'+id+'/events?after='+cursor);
      if(version!==epoch)return;
      if(chunk.length)events=chunk.reverse().concat(events);
      if(chunk.length===500)setTimeout(refresh,10);
    }
    const sources={knowledge:['ideas','learn'],code:['graph'],files:['files'],system:['env','tools'],usage:['usage']};
    const keys=(sources[page]||[]).filter(k=>!(k in extras)||k==='usage');
    const extra=await Promise.all(keys.map(k=>api(k)));
    if(version!==epoch)return;
    keys.forEach((k,i)=>extras[k]=extra[i]);
    overview=info;
    if(info.project_name)projectLabels.set(workspace,info.project_name);
    runId=id||'';
    data=details;
    $('notice').textContent='';
    set('connection','<i></i>Live updates');
    $('connection').className='connected';
    render();
  }catch(e){
    if(version===epoch){
      set('connection','Disconnected');
      $('connection').className='';
      report(e);
    }
  }finally{
    loading=false;
    if(version!==epoch)refresh();
  }
}
function navigate(target,id=runId){
  document.body.classList.remove('open');
  if($('modal').open)$('modal').close();
  if(runId!==id||target==='activity')events=[];
  if(runId!==id)data=null;
  runId=id;page=target;
  queryText=category='';
  extras={};paused=false;epoch++;
  set('filters','');
  set('page','<div class="loading">Loading…</div>');
  set('banner','');
  window.scrollTo(0,0);
  frame();
  if(workspace)refresh();else render();
}
function chooseProject(name){
  workspace=name;
  localStorage.setItem('agentfw_project',name);
  overview={runs:[],approvals:[]};
  events=[];data=null;
  navigate('overview','');
}
async function init(){
  const p=await api('projects');
  projects=p.projects;multi=p.multiple;
  canRename=!!p.labels;
  projectLabels=new Map(Object.entries(p.labels||{}));
  const prev=localStorage.getItem('agentfw_project');
  chooseProject(projects.includes(prev)?prev:projects[0]||'');
}
async function handle(action,v){
  switch(action){
    case 'nav': return navigate(v==='tools'?'activity':v);
    case 'tools': navigate('activity');category='tool';return;
    case 'openRun':return navigate('overview',v);
    case 'close':return $('modal').close();
    case 'menu':return document.body.classList.toggle(innerWidth<=950?'open':'collapsed');
    case 'theme':{
      const root=document.documentElement;
      root.dataset.theme=root.dataset.theme==='dark'?'light':'dark';
      localStorage.setItem('agentfw_theme',root.dataset.theme);frame();return;
    }
    case 'refresh':
      extras={};data=null;epoch++;
      if(!workspace)return init();
      await refresh();if(!$('notice').textContent)toast('Dashboard refreshed');return;
    case 'new':return newRun();
    case 'again':return newRun(overview.runs.find(x=>x.id===v));
    case 'resume':await api('runs/'+v+'/resume',{});navigate('overview',v);return;
    case 'create':return createDialog();
    case 'rename':return createDialog(true);
    case 'task':return taskDialog(v);
    case 'details':{
      const r=current(), settings=data.settings;
      return dialog('Run #'+r.number,'<div class="inline">'+badge(state(r))+'<code>'+h(r.id)+'</code></div>'+
        textGroup('Objective',r.objective)+textGroup('Started',dateTime(r.created_at))+textGroup('Finished',dateTime(r.finished_at))+
        textGroup('Provider',settings.provider)+textGroup('Pinned model',settings.model)+textGroup('Supervisor',data.coordination.supervisor)+textGroup('Guidance',data.coordination.guidance)+
        textGroup('Outcome',parse(data.outcome).reason)+pretty(data.metrics)+'<div class="spread">'+link('plan','Research & plan')+runAction(r)+'</div>');
    }
    case 'event':{
      const e=events.find(x=>x.n===Number(v))||data.events.find(x=>x.n===Number(v));
      if(!e)return;
      const refs=parse(e.refs,[]);
      return dialog(describe(e)[0],'<div class="inline">'+badge(e.status)+h(e.agent)+' · '+clock(e.at)+'</div>'+
        textGroup('Model',e.model)+textGroup('Task',taskById(e.task_id)?.title)+pretty(parse(e.detail,e.detail))+
        (taskById(e.task_id)?button('task','View task','outline',e.task_id):'')+
        refs.filter(id=>data.tools.some(t=>t.id===id)).map(id=>button('tool','Inspect tool call','outline',id)).join(''));
    }
    case 'call':return dialog('Model request',pretty(data.calls[Number(v)]));
    case 'tool':{
      const t=await api('runs/'+runId+'/tools/'+v);
      return dialog(t.tool,'<div class="inline">'+badge(t.ok?'ok':'failed')+clock(t.at)+' · '+t.duration_ms+' ms</div>'+
        (t.args?'<h3>Arguments</h3>'+pretty(parse(t.args,t.args)):'')+(t.output?'<h3>Output</h3>'+pretty(parse(t.output,t.output)):'')+
        textGroup('Error',t.error_type));
    }
    case 'pause': paused=!paused; render();if(!paused)refresh();return;
    case 'file':{
      const f=await api('file?path='+encodeURIComponent(v));
      return dialog(f.path,pretty(f.text)+(f.truncated?'<p>Preview truncated</p>':''));
    }
    case 'allow':case 'deny':{
      const a=overview.approvals.find(a=>a.id===v);
      if(!a)return;
      const res=await api('approvals/'+v,{approve:action==='allow'});
      if(!res.recorded)throw Error('This request has already been decided.');
      toast(action==='allow'?'Approved':'Denied');
      if(!busy() && !overview.approvals.some(b=>b.id!==v&&b.run_id===a.run_id)){
        await api('runs/'+a.run_id+'/resume',{});
        navigate('overview',a.run_id);
      }else refresh();
      return;
    }
    case 'accepted':case 'rejected':
      await api('ideas/'+v,{status:action});delete extras.ideas;return refresh();
    case 'models':{
      dialog('NIM catalog','Checking availability…');
      const m=await api('models');
      if($('modal').open && $('dialogTitle').textContent==='NIM catalog')
        dialog('NIM catalog',table(['Model','Tier','Credential','Catalog'],m.preferred.map(r=>'<tr><td>'+h(r.id)+'</td><td>'+h(r.tier)+'</td><td>'+h(r.credential===undefined?'Restart to check':r.credential||'Unset')+'</td><td>'+badge(r.available===null?'unknown':r.available?'available':'absent')+'</td></tr>')));
    }
  }
}
document.addEventListener('click',e=>{
  const b=e.target.closest('[data-action]');
  if(!b)return;
  const {action,value}=b.dataset;
  if(['allow','deny','resume','accepted','rejected'].includes(action))b.disabled=true;
  handle(action,value).catch(report).finally(()=>b.disabled=false);
});
document.addEventListener('change',e=>{
  const {id,value}=e.target;
  if(id==='runPick')navigate(page,value);
  if(id==='category'){category=value;render()}
  if(id==='project'){
    if(value==='+'){e.target.value=workspace;createDialog()}else chooseProject(value);
  }
  if(id==='provider'||id==='nimModel')providerHint();
});
document.addEventListener('input',e=>{
  if(e.target.id==='projectName'&&$('projectFolder'))$('projectFolder').placeholder=suggestedFolder();
  if(e.target.id==='filter'){queryText=e.target.value;render()}
});
document.addEventListener('submit',async e=>{
  e.preventDefault();
  const submit=e.submitter;
  if(submit)submit.disabled=true;
  try{
    if(e.target.id==='launch'){
      const provider=$('provider').value;
      const res=await api('runs',{objective:$('goal').value.trim(),provider,workers:Number($('workers').value),
        model:provider==='nim'?$('nimModel')?.value:undefined});
      navigate('overview',res.run_id);
    }else if(e.target.id==='createProject'){
      const res=await api('projects',{name:$('projectFolder').value.trim()||suggestedFolder(),display_name:$('projectName').value.trim()});
      projectLabels.set(res.project,res.display_name||res.project);
      projects.unshift(res.project);chooseProject(res.project);
    }else if(e.target.id==='renameProject'){
      const folder=workspace;
      const res=await api('projects/rename',{name:$('projectName').value.trim()});
      projectLabels.set(folder,res.display_name);
      $('modal').close();render();toast('Project renamed');
    }else if(e.target.id==='impact'){
      const r=await api('impact?symbol='+encodeURIComponent($('symbol').value));
      set('result',pretty(r));
    }
  }catch(err){report(err)}finally{if(submit)submit.disabled=false}
});
document.documentElement.dataset.theme=localStorage.getItem('agentfw_theme')||'light';
init().catch(e=>{set('connection','Disconnected');report(e)});
setInterval(()=>{
  if(!document.hidden && !loading && workspace && !paused && !$('modal').open)refresh();
},2500);
