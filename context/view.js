// Read the same CSV that is offered for download. Each row is a verified board ID.
const addProjections = (() => {
  const labels = ['Effective FG %','Two-point %','Three-point %','Free throw %','3PA share','Usage rate','Turnover rate','Assists per 100','Steals per 100','Off. rebound %'];
  const by = key => document.getElementById('t-' + key);
  const index = new Map();
  const metricValue = (x,i) => x == null ? '—' : x.toFixed(1) + (i===7||i===8 ? '' : '%');
  const key = (board,name) => JSON.stringify([board,name]);
  const controls = ['search','board','stat','sort','order'];
  labels.forEach((name,i) => by('stat').add(new Option(name,i)));
  let page = 0, ready = false;
  const groupName = b => b==='main' ? 'Main' : 'Limited';
  function summary(person) {
    const rows = labels.map((label,i) => {
      const v=person.values[i];
      return '<tr><td>'+label+'</td>'+[1,2,4].map(j=>'<td>'+metricValue(v[j],i)+'</td>').join('')+'</tr>';
    }).join('');
    return '<div class="translation-stats"><h3>ACC projections</h3><p>2025–26 results and estimated 2026–27 rates on an average ACC team.</p><table><thead><tr><th>Statistic</th><th>Observed</th><th>Opponent adjusted</th><th>Average ACC</th></tr></thead><tbody>'+rows+'</tbody></table><p>Assists and steals are per 100 estimated possessions. A dash indicates no attempts.</p></div>';
  }
  function openPerson(person){
    el('bio').innerHTML='<div class="eyebrow">'+groupName(person.board)+' board</div><h2>'+escapeText(person.name)+'</h2><p>'+escapeText(person.team)+'</p>'+summary(person);
    el('profile').showModal();
    el('profile').scrollTop=0;
  }
  function draw(){
    if(!ready)return;
    const query=by('search').value.trim().toLowerCase(), board=by('board').value;
    const i=+by('stat').value, sort=+by('sort').value, order=+by('order').value;
    const rows=[...index.values()].filter(r=>!board||r.board===board).map(person=>{
      const v=person.values[i],delta=v[4]==null?null:Number((Number(v[4].toFixed(1))-Number(v[1].toFixed(1))).toFixed(1));
      return {person,v,delta,score:sort===5?delta:v[sort]};
    }).sort((a,b)=> (a.score==null)-(b.score==null)||order*(a.score-b.score)||a.person.name.localeCompare(b.person.name));
    let rank=1;
    rows.forEach((r,j)=>{if(j && r.score!==rows[j-1].score)rank=j+1;r.rank=r.score==null?'—':rank});
    const filtered=rows.filter(({person:p})=>(p.name+' '+p.team).toLowerCase().includes(query));
    const start=page*25, body=by('body');
    body.replaceChildren();
    for(const {person,v,delta,rank} of filtered.slice(start,start+25)){
      const tr=body.insertRow();
      tr.insertCell().textContent=rank;
      const c=tr.insertCell(),link=document.createElement('button'),school=document.createElement('small');
      link.textContent=person.name;link.onclick=()=>openPerson(person);
      school.textContent=person.team;c.append(link,school);
      tr.insertCell().textContent=groupName(person.board);
      for(const j of [1,2,4])tr.insertCell().textContent=metricValue(v[j],i);
      const d=delta==null?null:+delta.toFixed(1);
      tr.insertCell().textContent=d==null?'—':(d>0?'+':'')+d.toFixed(1)+(i===7||i===8?'':' pp');
    }
    by('count').textContent=filtered.length?(start+1)+'–'+Math.min(start+25,filtered.length)+' of '+filtered.length+' players':'No players match these filters.';
    by('prev').disabled=!page; by('next').disabled=start+25>=filtered.length;
  }
  controls.forEach(k=>by(k).addEventListener(k==='search'?'input':'change',()=>{
    if(k==='stat')by('order').value=by('stat').value==='6'?'1':'-1';
    page=0;draw();
  }));
  by('prev').onclick=()=>{if(page){page--;draw()}};
  by('next').onclick=()=>{page++;draw()};
  const loaded=fetch('context/board.csv?v=1').then(r=>{
    if(!r.ok)throw Error(r.status);
    return r.text();
  }).then(text=>{
    const lines=text.trimEnd().split(/\r?\n/);
    const columns=lines.shift().split(',');
    const metrics=['efg','two','three','ft','three_share','usage','turnover','assists','steals','oreb'];
    metrics.forEach((m,i)=>{if(columns[8+i*5]!==m+'_ACC')throw Error('Unexpected column')});
    for(const line of lines){
      const [board,name,team,id,...cells]=line.split(/,(?=(?:[^"]*"[^"]*")*[^"]*$)/).map(s=>s.startsWith('"')?s.slice(1,-1).replaceAll('""','"'):s);
      const k=key(board,name);
      if(index.has(k)||!releasedScores[board]?.[name]||cells.length!==50)throw Error('Unexpected player record');
      const values=labels.map((_,i)=>cells.slice(i*5,i*5+5).map(x=>x===''?null:Number(x)));
      index.set(k,{board,name,team,id,values});
    }
    ready=true;draw();
  }).catch(()=>{index.clear();by('count').textContent='Projections unavailable. The CSV downloads are below.'});
  return function(board,name){
    const block=document.createElement('div');
    el('bio').append(block);
    el('profile').showModal();
    el('profile').scrollTop=0;
    loaded.then(()=>{
      const person=index.get(key(board,name));
      if(person)block.innerHTML=summary(person);
    });
  };
})();
