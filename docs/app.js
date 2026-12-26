import {compare, demoReference, errorClass, errorColors, nifti, quality, regionNames} from './analysis.js';
import {download, pdfReport} from './reports.js';
import {prepareSurface, render} from './surface.js';
const $ = id => document.getElementById(id);
const local = document.documentElement.dataset.mode === 'local' &&
  ['http://127.0.0.1:8765','http://localhost:8765'].includes(location.origin);
let automatic = local && location.hash !== '#review';
let reference=null, rows=null, overlay='current', region=0;
const intro = $('upload').querySelector('p');
const cpuText = [intro.textContent, $('privacy').textContent];
function configureForm(){
  $('switchMode').hidden=!local;
  $('switchMode').textContent=automatic?'Review an existing mask instead →':'Run local AI instead →';
  $('files').reset();
  $('progress').textContent='';
  $('maskRow').hidden=automatic;
  $('files').elements.mask.disabled=automatic;
  $('files').elements.mask.required=!automatic;
  if(automatic){
    [intro.textContent,$('privacy').textContent]=cpuText;
    $('files').querySelector('button').textContent='Run segmentation';
    return;
  }
  $('upload').querySelector('p').textContent = 'Select four co-registered, skull-stripped MRI sequences and their existing mask. Use little-endian NIfTI-1 (.nii or .nii.gz), 240 × 240 × 155, UPENN LPS atlas, 1 mm. Mask labels 0, 1, 2 and 3 or 4. Maximum 72 MiB per file.';
  $('privacy').textContent = 'Files stay in this browser. The live viewer measures your supplied mask. Automatic segmentation requires the local Python edition and verified model files. Keep downloaded reports private.';
  $('files').querySelector('button').textContent = 'View study';
}
$('switchMode').onclick=()=>{automatic=!automatic;configureForm()};
configureForm();
const icons = {
  upload:'M12 16V3m-6 6 6-6 6 6M4 15v5h16v-5',
  download:'M12 3v13m-6-6 6 6 6-6M4 15v5h16v-5',
  expand:'M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5',
  cross:'M12 2v5m0 10v5M2 12h5m10 0h5M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0',
  reset:'M4 10a8 8 0 1 1 2 8M4 4v6h6',
  info:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v5m0-9v.2',
  check:'M12 3l8 4v5q0 6-8 9-8-3-8-9V7zM8 12l3 3 5-6',
  chevron:'M9 6l6 6-6 6',
  eye:'M2 12q10-15 20 0-10 15-20 0M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  off:'M2 12q10-15 20 0-10 15-20 0M3 3l18 18',
};
const icon = key => '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+icons[key]+'"/></svg>';
for (const i of document.querySelectorAll('[data-icon]')) i.innerHTML = icon(i.dataset.icon);
const colors = [null,[181,142,252],[58,209,197],[255,162,91]];
const labels = ['', 'Non-enhancing / necrotic core', 'Peritumoral signal', 'Enhancing tumour'];
const planes = [
  {title:'Axial', x:0, y:1, slice:2, edges:'APRL'},
  {title:'Coronal', x:0, y:2, slice:1, edges:'SIRL'},
  {title:'Sagittal', x:1, y:2, slice:0, edges:'SIAP'},
  {title:'3D tumour', model:true},
];
let data, cursor, layers, channel, angle, cross;
const ml = value => value.toFixed(2)+' mL';
const ratio = value => value === null ? '—' : (100*value).toFixed(1)+'%';
function parse(buffer) {
  const headerSize = new DataView(buffer).getUint32(0,true);
  const study = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,4,headerSize)));
  const voxels = study.shape.reduce((a,b) => a*b);
  let offset = 4 + headerSize;
  study.images = Array.from({length:5}, () => {
    const volume = new Uint8Array(buffer, offset, voxels);
    offset += voxels;
    return volume;
  });
  function read(count, Type) {
    const block = new Type(buffer.slice(offset,offset+4*count));
    offset += 4*count;
    return block;
  }
  study.model = prepareSurface(study.surfaces.map(mesh => ({
    label:mesh.label, vertices:read(mesh.vertices*3,Float32Array),
    faces:read(mesh.faces*3,Uint32Array), normals:read(mesh.vertices*3,Float32Array)
  })));
  return study;
}
function rangeStyle(input) {
  input.style.setProperty('--pct',(input.value-input.min)/(input.max-input.min)*100+'%');
}
function setupPanel(p) {
  const panel = document.createElement('article');
  panel.className = 'panel';
  if (p.model) panel.id = 'model';
  const edges = p.model ? '' : ['top','bottom','left','right'].map((side,i) =>
    '<span class="axis '+side+'">'+p.edges[i]+'</span>').join('');
  panel.innerHTML = '<div class="bar">'+p.title+'<span></span><button class="icon" aria-label="Expand '+p.title+'">'+icon('expand')+'</button></div>'+
    '<div class="slice"><canvas aria-label="'+p.title+'"></canvas>'+edges+'</div>'+
    (p.model ? '<div class="hint">Drag to rotate · Hide outer layers to see the core</div>' :
      '<div class="slider">1<input type="range" min="1" aria-label="'+p.title+' slice"><span></span></div>');
  $('views').append(panel);
  p.canvas = panel.querySelector('canvas');
  p.panel = panel;
  const expand = panel.querySelector('button');
  expand.onclick = () => {
    const active = panel.classList.toggle('focused');
    $('views').classList.toggle('focus',active);
    expand.setAttribute('aria-label',(active?'Restore ':'Expand ')+p.title);
  };
  if (p.model) {
    p.canvas.onpointerdown = e => p.canvas.setPointerCapture(e.pointerId);
    p.canvas.onpointermove = e => {
      if (!data || !p.canvas.hasPointerCapture(e.pointerId)) return;
      angle[0] += e.movementX * .015;
      angle[1] += e.movementY * .015;
      drawModel();
    };
    return;
  }
  p.slider = panel.querySelector('input');
  p.slider.oninput = () => {cursor[p.slice] = Number(p.slider.value)-1; drawSlices()};
  p.canvas.onpointerdown = e => {
    if (!data) return;
    const bounds = p.canvas.getBoundingClientRect();
    const voxel = (position, dim) => Math.min(data.shape[dim]-1,Math.max(0,Math.floor(position*data.shape[dim])));
    cursor[p.x] = voxel((e.clientX-bounds.left)/bounds.width,p.x);
    const y = (e.clientY-bounds.top)/bounds.height;
    cursor[p.y] = voxel(p.y === 2 ? 1-y : y,p.y);
    drawSlices();
  };
  p.canvas.onwheel = e => {
    e.preventDefault();
    if (!data) return;
    cursor[p.slice] = Math.min(data.shape[p.slice]-1,Math.max(0,cursor[p.slice]+Math.sign(e.deltaY)));
    drawSlices();
  };
}
planes.forEach(setupPanel);
function dimensions(p,w,h) {
  const parent = p.canvas.parentElement;
  const scale = Math.min((parent.clientWidth-35)/w,parent.clientHeight/h);
  if (scale <= 0) return false;
  p.canvas.style.width = w*scale+'px';
  p.canvas.style.height = h*scale+'px';
  return true;
}
function drawSlices() {
  if (!data) return;
  const stride = [data.shape[1]*data.shape[2],data.shape[2],1];
  const contrast = $('contrast').value / 100;
  const brightness = $('brightness').value / 100;
  $('bright').textContent = $('brightness').value+'%';
  $('contrastValue').textContent = $('contrast').value+'%';
  rangeStyle($('brightness'));
  rangeStyle($('contrast'));
  const alpha = $('opacity').value/100;
  $('alpha').textContent = $('opacity').value+'%';
  rangeStyle($('opacity'));
  for (const p of planes.slice(0,3)) {
    const w = data.shape[p.x], h = data.shape[p.y];
    if (!dimensions(p,w,h)) continue;
    const n = data.shape[p.slice];
    p.slider.max = n;
    p.slider.value = cursor[p.slice]+1;
    rangeStyle(p.slider);
    p.panel.querySelector('.bar span').textContent = p.slider.value+' / '+n;
    p.panel.querySelector('.slider span').textContent = n;
    p.canvas.width = w;
    p.canvas.height = h;
    const ctx = p.canvas.getContext('2d');
    const frame = ctx.createImageData(w,h);
    for (let y = 0; y < h; y++) {
      const start = cursor[p.slice]*stride[p.slice] + (p.y===2?h-1-y:y)*stride[p.y];
      for (let x=0; x<w; x++) {
        const voxel = start + x*stride[p.x];
        const raw = data.images[channel][voxel], label = data.images[4][voxel];
        const code = overlay==='errors' ? errorClass(label,reference[voxel],region)
          : overlay==='reference' ? reference[voxel] : label;
        const tint = overlay==='errors' ? errorColors[code] : layers[code] && colors[code];
        const intensity = raw ? Math.min(255,Math.max(0,((raw-128)*contrast+128)*brightness)) : 0;
        const offset = 4*(y*w+x);
        for (let k = 0; k < 3; k++) {
          frame.data[offset+k] = tint ? tint[k]*alpha + intensity*(1-alpha) : intensity;
        }
        frame.data[offset+3] = intensity || tint ? 255 : 0;
      }
    }
    ctx.putImageData(frame,0,0);
    if (cross) {
      const x = cursor[p.x]+.5;
      const y = (p.y===2?h-1-cursor[p.y]:cursor[p.y])+.5;
      ctx.strokeStyle='rgba(160,255,239,.56)';
      ctx.lineWidth=.7;
      ctx.beginPath();
      ctx.moveTo(x,0);ctx.lineTo(x,y-5);ctx.moveTo(x,y+5);ctx.lineTo(x,h);
      ctx.moveTo(0,y);ctx.lineTo(x-5,y);ctx.moveTo(x+5,y);ctx.lineTo(w,y);
      ctx.stroke();
    }
  }
}
function drawModel() {
  const p = planes[3];
  if (!data || !dimensions(p,1,1)) return;
  p.canvas.width = p.canvas.height = Math.min(760,Math.ceil(p.canvas.clientWidth*1.4));
  render(p.canvas,data.model,angle,layers,colors);
  p.panel.querySelector('.hint').textContent = data.surfaces.some(s=>layers[s.label])
    ? 'Drag to rotate · Hide outer layers to see the core' : 'No visible surfaces';
}
const resize = new ResizeObserver(()=>{drawSlices();drawModel()});
planes.forEach(p=>resize.observe(p.canvas.parentElement));
function redraw() {
  for (const button of document.querySelectorAll('[data-channel]')) {
    button.setAttribute('aria-pressed',Number(button.dataset.channel)===channel);
  }
  for (const button of document.querySelectorAll('.layer')) {
    const visible = layers[button.dataset.label];
    button.setAttribute('aria-pressed',visible);
    button.querySelector('i').innerHTML = icon(visible?'eye':'off');
  }
  $('toggle').textContent = layers.some(Boolean)?'Hide all':'Show all';
  $('cross').setAttribute('aria-pressed',cross);
  drawSlices();drawModel();
}
function reset() {
  cursor = [...data.centre];
  layers = [false,true,true,true];
  angle = [-.58,.23];
  cross = true;
  channel = 1;
  $('brightness').value = $('contrast').value = 100;
  $('opacity').value = 65;
  redraw();
}
for (const [i,label] of [2,1,3].entries()) {
  const button = document.createElement('button');
  button.className = 'layer';
  button.dataset.label = label;
  const color = 'rgb('+colors[label].join(',')+')';
  button.innerHTML = '<span></span>'+labels[label]+'<i></i>';
  button.querySelector('span').style.background = color;
  document.querySelectorAll('.distribution span')[i].style.background = color;
  button.onclick = () => {layers[label]=!layers[label];redraw()};
  $('layers').append(button);
}
for (const button of document.querySelectorAll('[data-channel]')) {
  button.onclick = () => {channel=Number(button.dataset.channel);redraw()};
}
$('brightness').oninput = $('contrast').oninput = $('opacity').oninput = drawSlices;
$('toggle').onclick = () => {const show=!layers.some(Boolean);layers=[false,show,show,show];redraw()};
$('cross').onclick = () => {cross=!cross;redraw()};
$('reset').onclick = reset;
document.onkeydown = e => {
  if (e.key === 'Escape' && !document.querySelector('dialog[open]')) document.querySelector('.focused button')?.click();
};
function display(study) {
  data = study;
  $('loading').hidden=true;
  setReference(null);
  data.warnings.push(...quality(data.images[4],data.shape));
  $('warningBox').hidden=!data.warnings.length;
  $('warningBox').replaceChildren(...data.warnings.map(msg=>{
    const p=document.createElement('p'); p.textContent=msg; return p;
  }));
  $('compare').disabled=false;
  document.querySelector('.focused button')?.click();
  $('name').textContent = data.demo?'Synthetic study':data.provided?'Local mask':'Local prediction';
  $('study').textContent = data.shape.join(' × ')+' · 1 mm isotropic · LPS';
  $('restore').hidden = data.demo;
  $('quality').classList.toggle('warning', data.warnings.length > 0);
  $('quality').querySelector('span').textContent = data.warnings.length
    ? 'Review QC · '+data.warnings.length+' notice'+(data.warnings.length > 1?'s':'') : 'Study details & QC';
  $('export').disabled = false;
  const f = data.features;
  $('wt').textContent = f.wt_ml.toFixed(2);
  $('tc').textContent = ml(f.tc_ml);
  $('et').textContent = ml(f.et_ml);
  $('tcr').textContent = ratio(f.tc_over_wt);
  $('etr').textContent = ratio(f.et_over_wt);
  $('ratioNote').textContent = f.wt_ml ? 'Percentages relative to whole tumour' : 'Ratios undefined for zero whole tumour';
  document.querySelectorAll('.distribution span').forEach((span,i) => {
    span.style.flex = f.label_counts[[2,1,3][i]];
  });
  $('eroded').textContent = ml(data.contracted);
  $('dilated').textContent = ml(data.expanded);
  reset();
}
function explain(title, paragraphs) {
  $('title').textContent = title;
  $('description').replaceChildren(...paragraphs.map(text=>{
    const node = document.createElement('p');
    node.textContent = text;
    return node;
  }));
  $('details').showModal();
}
function notes() {
  return [
    data.demo ? 'Deterministic synthetic phantom with simulated labels. No patient or model prediction.' :
      data.provided ? 'Local MRI with a user-supplied segmentation mask. Confirm label meaning and alignment.' : 'SegResNet · frozen Fold 00 epoch 15 · raw four-class prediction. Verify anatomical alignment and review boundaries manually.',
    $('study').textContent,
    ...data.warnings,
    'Research use only. Volume sensitivity illustrates a simulated 1 mm shift within nonzero image support. It does not estimate confidence or prognosis.',
    'Click any slice to move the linked views. Scroll over the image to step through slices. Drag the 3D surface to rotate.',
  ];
}
$('quality').onclick = () => explain('Study details & QC',notes().concat(JSON.stringify(data.provenance)));
$('info').onclick = () => explain('Volume sensitivity',[
  'Each simulation contracts or expands the whole-tumour mask by one 1 mm voxel along the six neighbouring grid directions. Expansion stays inside nonzero image support.',
  'The values show sensitivity to boundary changes. They are illustrative scenarios without calibrated probability coverage.'
]);
$('guide').onclick = () => explain('Explore a study', [
  'Start with the synthetic example. Choose T1, T1ce, T2 or FLAIR. Click any slice to move the crosshairs, scroll to change depth or expand a view.',
  'Drag the 3D tumour to rotate it. Hide the teal layer to reveal the core. Use brightness, contrast and overlay opacity for visual review. Reset views restores the initial settings.',
  'Volumes include every label even when hidden. The two simulated boundary shifts show how a 1 mm change affects the measurement.',
  local ? 'Open MRI runs the installed SegResNet model on four compatible volumes.' : 'Open MRI reads four NIfTI scans and a matching mask on this device. For automatic segmentation, see the local edition in the NeuroSlice-MRI repository.',
  'Compare adds a reference after prediction. In the demo the comparison uses a synthetic shift. Choose a region to see extra, missed and overlapping voxels. Use Largest discrepancy to jump to the axial slice with the most errors.',
  'Layer visibility affects the 3D model and individual masks. Error overlays always use the full selected region. An em dash means an undefined denominator. Quality notices prompt review and do not measure confidence.',
  'Downloads saves a NIfTI mask or a report with the current three slices and measurements. Use de-identified research studies only.'
]);
$('open').onclick = () => $('upload').showModal();
for (const close of document.querySelectorAll('.close')) close.onclick = () => close.closest('dialog').close();
async function loadDemo() {
  $('loading').hidden = false;
  try {
    const response = await fetch(local ? '/api/demo' : './phantom.bin');
    if (!response.ok) throw new Error();
    const stream = local ? response.body : response.body.pipeThrough(new DecompressionStream('gzip'));
    display(parse(await new Response(stream).arrayBuffer()));
    $('loading').hidden = true;
  } catch {
    $('loading').hidden=true;
    if(!data) $('name').textContent='Demo unavailable. Open MRI to start.';
  }
}
$('restore').onclick = loadDemo;
$('upload').onclose = () => {
  $('files').reset();
  $('progress').textContent = '';
};
$('files').onchange = event => {
  if (event.target.type === 'file') {
    $('files').elements.authorized.checked = false;
    $('progress').textContent = '';
  }
};
$('files').onsubmit = async event => {
  event.preventDefault();
  const form = new FormData(event.target);
  const dialog = $('upload');
  const controls = event.target.querySelectorAll('input,button');
  controls.forEach(el => el.disabled = true);
  $('switchMode').disabled = dialog.querySelector('.close').disabled = true;
  dialog.oncancel = e => e.preventDefault();
  $('progress').textContent = 'Checking images and running CPU inference…';
  try {
    if (!automatic) {
      const {openStudy} = await import('./study.js');
      display(await openStudy(form, message => $('progress').textContent = message));
      dialog.close();
      return;
    }
    form.delete('mask');
    const response = await fetch('/api/segment',{method:'POST', body:form});
    if (!response.ok) {
      $('progress').textContent = response.status===413?'Upload exceeds 200 MiB.':(await response.json()).error;
      return;
    }
    display(parse(await response.arrayBuffer()));
    event.target.reset();
    $('progress').textContent = '';
    dialog.close();
  } catch (error) {
    $('progress').textContent = !automatic ? error.message : 'Study could not be processed. Check the local server and input files.';
  } finally {
    controls.forEach(el => el.disabled = false);
    $('switchMode').disabled = dialog.querySelector('.close').disabled = false;
    $('files').elements.mask.disabled=automatic;
    dialog.oncancel = null;
  }
};
$('htmlReport').onclick = () => {
  const f = data.features;
  if (!data.demo && !confirm('This report contains private MRI slices and measurements. Save an HTML copy on this device?')) return;
  const report = document.implementation.createHTMLDocument('NeuroSlice · Research report');
  const add = (tag,text) => {
    const node = report.createElement(tag);
    node.textContent = text;
    report.body.append(node);
  };
  const style = report.createElement('style');
  style.textContent = 'body{max-width:860px;padding:28px;margin:auto;font:16px/1.5 system-ui;color:#172332}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}img{width:31%;margin-right:1%;vertical-align:middle;background:black}';
  report.head.append(style);
  add('h1','NeuroSlice · '+$('name').textContent);
  notes().slice(0,-1).forEach(text => add('p',text));
  add('h2','Tumour volumes');
  add('p',settings()+' · '+legend());
  if(rows) {
    add('p',$('comparisonNote').textContent);
    add('pre',JSON.stringify(rows,null,2));
  }
  add('p','Whole tumour '+ml(f.wt_ml)+' · Core '+ml(f.tc_ml)+' ('+ratio(f.tc_over_wt)+') · Enhancing '+ml(f.et_ml)+' ('+ratio(f.et_over_wt)+')');
  add('p','Simulated whole-tumour contraction '+ml(data.contracted)+' · Expansion '+ml(data.expanded));
  add('h2',document.querySelector('[data-channel][aria-pressed=true]').textContent+' · Axial, coronal and sagittal');
  const active = document.querySelector('.focused button');
  if (active) {active.click();drawSlices()}
  for (const p of planes.slice(0,3)) {
    const image = report.createElement('img');
    image.src = p.canvas.toDataURL();
    report.body.append(image);
  }
  if (active) active.click();
  add('p','Slices '+planes.slice(0,3).map(p=>cursor[p.slice]+1).join(' / ')+' · Overlay opacity '+$('alpha').textContent);
  add('p','Brightness '+$('bright').textContent+' · Contrast '+$('contrastValue').textContent);
  add('p','Visible layers — '+(labels.filter((_,i)=>layers[i]).join(', ') || 'None'));
  add('h2','Provenance and raw measurements');
  add('pre',JSON.stringify({features:f,provenance:data.provenance},null,2));
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob(['<!doctype html><meta charset="utf-8">',report.documentElement.outerHTML],{type:'text/html'}));
  link.download = 'neuroslice-'+(data.demo?'synthetic':'local')+'-report.html';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),15000);
};

function updateComparison(){
  $('comparison').hidden=!rows;
  $('compare').textContent=rows?'End comparison':'Compare';
  $('compare').setAttribute('aria-pressed',Boolean(rows));
  if(!rows){
    $('compareStats').replaceChildren();
    $('comparisonNote').textContent='';
    return;
  }
  for(const button of document.querySelectorAll('[data-layer]'))
    button.setAttribute('aria-pressed',button.dataset.layer===overlay);
  const row=rows[region];
  $('legend').hidden=overlay!=='errors';
  $('jump').disabled=row.worst===null;
  $('jump').textContent=row.worst===null?'No differing voxels':'Largest discrepancy ↗';
  const metrics={'Dice':ratio(row.dice),'Precision':ratio(row.precision),'Sensitivity':ratio(row.sensitivity),
    'Extra voxels':row.fp.toLocaleString(),'Missed voxels':row.fn.toLocaleString(),'Δ volume':row.delta.toFixed(3)+' mL'};
  $('compareStats').replaceChildren(...Object.entries(metrics).map(([label,value])=>{
    const cell=document.createElement('div'), val=document.createElement('strong');
    val.textContent=value;cell.append(label,val);return cell;
  }));
  $('comparisonNote').textContent=(data.demo?'Simulation with a 5 mm shifted phantom. No AI prediction. ':'Supplied reference. ')+
    'Scores use full 3D masks. Δ = current minus reference. 3D view and volumes show the current mask.'+
    (overlay==='errors'?' Layer switches affect 3D only.':'')+
    (row.dice===null||row.precision===null||row.sensitivity===null?' — means undefined.':'');
}
function setReference(ref){
  rows=ref?compare(data.images[4],ref,data.shape):null;
  reference=ref;
  overlay=ref?'errors':'current';
  region=0;
  $('region').value='0';
  updateComparison();
}
for(const button of document.querySelectorAll('[data-layer]')){
  button.onclick=()=>{overlay=button.dataset.layer;updateComparison();drawSlices()};
}
$('region').onchange=()=>{region=Number($('region').value);overlay='errors';updateComparison();drawSlices()};
$('jump').onclick=()=>{cursor[2]=rows[region].worst;overlay='errors';updateComparison();drawSlices()};
$('compare').onclick=()=>{
  if(!reference && !data.demo){$('reference').showModal();return}
  setReference(reference?null:demoReference(data.images[4],data.shape));
  drawSlices();
};
$('reference').onclose=()=>{$('referenceForm').reset();$('refStatus').textContent=''};
$('refFile').onchange=()=>{$('refCheck').checked=false;$('refStatus').textContent=''};
$('referenceForm').onsubmit=async e=>{
  e.preventDefault();
  const file=$('refFile').files[0], dialog=$('reference');
  const controls=dialog.querySelectorAll('input,button');
  controls.forEach(c=>c.disabled=true);
  dialog.oncancel=e=>e.preventDefault();
  $('refStatus').textContent='Checking reference and comparing full masks…';
  try{
    const {readReference}=await import('./study.js');
    setReference(await readReference(file));
    drawSlices();dialog.close();
  }catch(error){$('refStatus').textContent=error.message}
  finally{controls.forEach(c=>c.disabled=false);dialog.oncancel=null}
};
function settings(){
  return (overlay==='errors'?'Errors / '+regionNames[region]:overlay==='reference'?'Reference':'Current mask')+
    ' / '+$('alpha').textContent+' opacity';
}
function legend(){
  if(overlay==='errors')return 'Amber = extra    /    Pink = missed    /    Mint = overlap';
  return 'Visible layers   '+(['','Violet = non-enhancing core','Teal = peritumoral','Orange = enhancing'].filter((_,i)=>layers[i]).join(' / ')||'None');
}
$('export').onclick=()=>{
  $('downloadInfo').textContent=data.demo?'Synthetic example only. No patient data.':'Keep these files private. They contain study images or segmentations.';
  $('downloadStatus').textContent='';
  $('downloads').showModal();
};
const filename=()=> 'neuroslice-'+(data.demo?'synthetic':data.provided?'supplied':'prediction');
$('saveMask').onclick=async()=>{
  $('saveMask').disabled=true;
  try{
    const name=filename();
    const bytes=nifti(data.images[4],data.shape,data.affine);
    const blob=new Blob([bytes],{type:'application/octet-stream'});
    if(typeof CompressionStream==='undefined')download(blob,name+'.nii');
    else download(await new Response(blob.stream().pipeThrough(new CompressionStream('gzip'))).blob(),name+'.nii.gz');
  }catch(error){$('downloadStatus').textContent=error.message}
  finally{$('saveMask').disabled=false}
};
$('pdf').onclick=()=>{
  const active=document.querySelector('.focused button');
  try{
    if(active){active.click();drawSlices()}
    const views=planes.slice(0,3).map(p=>({canvas:p.canvas,label:p.title+'   /   '+(cursor[p.slice]+1)}));
    download(pdfReport({title:$('name').textContent,study:data,views,
      sequence:document.querySelector('[data-channel][aria-pressed=true]').textContent,
      settings:settings(),legend:legend(),comparison:rows,
      notices:data.warnings.length?data.warnings:['Review all boundaries and alignment. Automated checks cannot establish accuracy.']
    }),filename()+'.pdf');
  }catch(error){$('downloadStatus').textContent=error.message}
  finally{if(active)active.click()}
};
loadDemo().then(()=>{
  if(location.hash==='#open'||location.hash==='#review')$('open').click();
  if(location.hash==='#compare'&&data?.demo)$('compare').click();
});
