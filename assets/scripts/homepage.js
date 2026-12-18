'use strict';
const $ = (selector, root = document) => root.querySelector(selector);
const all = (selector, root = document) => [...root.querySelectorAll(selector)];
let language = 'zh';
const translate = root => {
  for (const item of all('[data-zh]', root)) item.textContent = item.dataset[language];
};
const translated = (zh,en) => language === 'zh' ? zh : en;
const sections = $('#sections');
const links = all('a',sections);
const menu = $('#hamburger');
function showMenu(open){
  menu.setAttribute('aria-expanded',String(open));
  sections.classList.toggle('open', open);
}
menu.addEventListener('click',()=>showMenu(!sections.classList.contains('open')));
document.addEventListener('click',event=>{
  if(!menu.contains(event.target)) showMenu(false);
});
document.addEventListener('keydown',event=>{
  if(event.key==='Escape' && sections.classList.contains('open')){
    showMenu(false);
    menu.focus();
  }
});
function markSection(){
  const atEnd = window.innerHeight + scrollY >= document.documentElement.scrollHeight-3;
  let current = links[0];
  const top = $('.bar').offsetHeight+46;
  for (const link of links.slice(1)){
    const element = $(link.hash);
    if(element.getBoundingClientRect().top > top) continue;
    // On desktop the two highlights share a row. Prefer the requested section.
    if(element.id === 'software' && Math.abs(element.getBoundingClientRect().top-$('#news').getBoundingClientRect().top)<2 && location.hash!=='#software') continue;
    current=link;
  }
  if(atEnd) current=links.at(-1);
  for(const link of links){
    if(link === current) link.setAttribute('aria-current','location');
    else link.removeAttribute('aria-current');
  }
}
addEventListener('scroll', markSection,{passive:true});
addEventListener('resize',markSection);
addEventListener('hashchange',markSection);

const detail = $('#detail');
const panel = $('#panel');
let newsFilter = '';
function selectNews(value){
  newsFilter = value;
  for(const item of all('.news-item',panel)) item.hidden = value!=='' && item.dataset.kind!==value;
  for(const b of all('[data-filter]',panel)) b.setAttribute('aria-pressed',String(b.dataset.filter===value));
}
function openPanel(id){
  const fromArchive = Boolean(detail.open && $('#filters',panel));
  if(!detail.open) newsFilter = '';
  panel.replaceChildren(document.getElementById(id).content.cloneNode(true));
  translate(panel);
  $('h2',panel).id='detail-title';
  if(id==='archive'){
    const list=$('.news-list',panel);
    const items=[...all('.news-item',list),...all('#news .news-item').map(item=>item.cloneNode(true))];
    items.sort((a,b)=>$('time',b).textContent.localeCompare($('time',a).textContent));
    list.replaceChildren(...items);
    selectNews(newsFilter);
  }
  if(fromArchive){
    const back=document.createElement('button');
    back.className='dialog-back';
    back.dataset.open='archive';
    back.textContent=translated('← 全部动态','← All news');
    panel.prepend(back);
  }
  if(!detail.open) detail.showModal();
  else $('form button',detail).focus();
  detail.scrollTop=0;
}
document.addEventListener('click',event=>{
  const trigger = event.target.closest('[data-open]');
  const filter = event.target.closest('[data-filter]');
  if(trigger && !event.ctrlKey && !event.metaKey && !event.shiftKey && detail.showModal){
    event.preventDefault();
    openPanel(trigger.dataset.open);
  }
  if(filter) selectNews(filter.dataset.filter);
  if(event.target===detail) detail.close();
});
detail.addEventListener('close',()=>{if(!detail.open) panel.replaceChildren()});

const notes = all('.note-row');
const topics = all('[data-topic]',$('#topics'));
const input = $('#query');
const more = $('#more-notes');
let topic = '';
let expanded = false;
function filterNotes(){
  const terms = input.value.trim().toLowerCase().split(/\s+/);
  const matches = notes.filter(note=>(!topic || note.dataset.topic===topic || note.dataset.tags.split('|').includes(topic)) &&
    terms.every(term=>note.dataset.search.toLowerCase().includes(term)));
  const show = new Set(expanded ? matches : matches.slice(0,5));
  notes.forEach(note=>{note.hidden=!show.has(note)});
  topics.forEach(btn=>btn.setAttribute('aria-pressed',String(btn.dataset.topic===topic)));
  $('.empty').hidden = matches.length>0;
  $('#count').textContent = translated('共 '+matches.length+' 篇笔记', matches.length+' notes');
  more.hidden=matches.length<=5;
  more.setAttribute('aria-expanded',String(expanded));
  $('span',more).textContent = expanded ? translated('收起笔记','Show fewer') :
    translated('查看全部 '+matches.length+' 篇笔记','Show all '+matches.length+' notes');
}
topics.forEach(btn=>btn.addEventListener('click',()=>{
  topic=btn.dataset.topic;
  expanded=false;
  filterNotes();
}));
input.addEventListener('input',()=>{expanded=false;filterNotes()});
$('#reset').addEventListener('click',()=>{
  topic='';input.value='';expanded=false;filterNotes();input.focus();
});
more.addEventListener('click',()=>{
  expanded=!expanded;
  filterNotes();
  if(!expanded) $('#notes').scrollIntoView();
});
const papers=$('#more-papers');
function showPapers(open){
  papers.setAttribute('aria-expanded',String(open));
  for(const paper of all('.paper-row').slice(3)) paper.hidden=!open;
  $('span',papers).textContent=open?translated('收起论文','Show fewer'):translated('更多论文与预印本','More articles & preprints');
}
papers.addEventListener('click',()=>{
  const open=papers.getAttribute('aria-expanded')!=='true';
  showPapers(open);
  if(!open) $('#publications').scrollIntoView();
});
function applyLanguage(){
  document.documentElement.lang=translated('zh-CN','en');
  document.title=translated('闫章存 Zhangcun Yan · 交通运输工程','Zhangcun Yan · Transportation Engineering');
  $('.lang').setAttribute('aria-label',translated('Switch to English','切换到中文'));
  input.placeholder=translated('搜索笔记','Search notes');
  translate(document);
  filterNotes();
  showPapers(papers.getAttribute('aria-expanded')==='true');
  markSection();
}
$('.lang').addEventListener('click',()=>{
  language=translated('en','zh');
  applyLanguage();
});
const queryTopic = new URLSearchParams(location.search).get('topic');
if(queryTopic && !topics.some(b=>b.dataset.topic===queryTopic) && notes.some(n=>n.dataset.tags.split('|').includes(queryTopic))){
  const old=document.createElement('button');
  old.textContent=queryTopic; old.dataset.topic=queryTopic;
  old.addEventListener('click',()=>{topic=queryTopic;expanded=false;filterNotes()});
  $('#topics').append(old);
  topics.push(old);
}
if(topics.some(b=>b.dataset.topic===queryTopic)) topic=queryTopic;
function followBookmark(){
  const id = location.hash.slice(1).toLowerCase().replaceAll('_','-');
  const note = notes.find(n=>n.id.replaceAll('_','-')===id);
  const target=document.getElementById(id);
  const details=target?.closest('details');
  if(details){
    details.open=true;
    requestAnimationFrame(()=>details.scrollIntoView());
  }

  if(id.startsWith('yolo-')){
    const yolo=notes.find(n=>n.id==='note-yolov8-object-detection');
    if(yolo) location.replace(yolo.href+'#'+id);
  }
  if(note) location.replace(note.href);
}
applyLanguage();
followBookmark();
addEventListener('hashchange',followBookmark);
addEventListener('load',markSection);
