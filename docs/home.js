const $ = id => document.getElementById(id);
const sequences = [...document.querySelectorAll('.sequence button')];
const depth = document.querySelector('.depth input');
function preview(channel) {
  sequences.forEach((b,i) => b.setAttribute('aria-pressed', i===channel));
  $('brain').style.backgroundPosition = (channel*100/3)+'% '+(depth.value*100/16)+'%';
  $('plane').textContent = String(53+depth.value*4).padStart(3,'0');
}
sequences.forEach((button,i) => button.onclick=()=>preview(i));
depth.oninput=()=>preview(sequences.findIndex(b=>b.getAttribute('aria-pressed')==='true'));
if (document.documentElement.dataset.mode==='local') {
  $('mode').textContent='Local CPU edition · Four MRI sequences';
  $('openStudy').textContent='Run AI';
  $('ai').textContent='Review an existing mask →';
  $('ai').href=$('reviewLink').href='./viewer.html#review';
  $('run').href='./viewer.html#open';
}
// Published aggregate data only. Order: Dice, precision, sensitivity, HD95 and volume MAE.
const cohorts = {
  full: [.8418,'Five-fold UPENN-GBM development evaluation. One prediction per patient. The regional averages combine five frozen models.',
    [[.8533,.8380,.8947,23.77,10.07],[.8739,.8710,.8972,15.80,2.74],[.7983,.7631,.8699,10.81,2.75]]],
  batch:[.82370346,'Nine linked BraTS studies across four models. These patients also appear in the development cohort. One further study had unresolved identity and was excluded.',
    [[.77805955,.77913552,.82623548,41.44159533,18.35077778],[.88027457,.88225169,.88870138,13.70154816,3.26466667],[.81277627,.79344861,.84641886,10.90429037,2.91166667]]],
  app:[.82416175,'Only two of the nine linked studies were held out of Fold 00 training. These two cases cannot establish reliability for new patients.',
    [[.73765195,.63968154,.9242819,67.12906106,21.745],[.89054946,.87477621,.91693628,9.80710759,1.6465],[.84428384,.81863881,.87252645,1.82514077,.321]]]
};
function dashboard() {
  const [macro,context,rows]=cohorts[$('cohort').value];
  const pct=v=>(v*100).toFixed(2)+'%';
  $('macro').textContent=pct(macro);
  $('context').textContent=context;
  $('mae').textContent=rows[0][4].toFixed(2)+' mL';
  $('surface').textContent=rows[0][3].toFixed(2)+' mm';
  $('regional').innerHTML=rows.map(([d,p,s,h,m],i)=>
    '<tr><td>'+['Whole tumour','Tumour core','Enhancing tumour'][i]+'</td><td><i><b style="width:'+100*d+'%"></b></i>'+pct(d)+'</td><td>'+pct(p)+'</td><td>'+pct(s)+'</td><td>'+h.toFixed(2)+' mm</td><td>'+m.toFixed(2)+' mL</td></tr>').join('');
}
$('cohort').onchange=dashboard;
dashboard();
