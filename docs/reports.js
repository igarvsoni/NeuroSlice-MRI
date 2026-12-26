// Offline single-page A4 report. PDF text is restricted to printable ASCII. Images
// are the current three canvas views and never sourced from a network service.
const ascii = value => String(value).replaceAll('×','x').replaceAll('−','-')
  .replaceAll('—','N/A').replaceAll('·','/').replace(/[^ -~]/g,' ');
const escaped = text => ascii(text).replace(/[()\\]/g,'\\$&');
const pct=v=>v==null?'N/A':(100*v).toFixed(2)+'%';
export function download(blob,name) {
  const link=document.createElement('a');
  link.href=URL.createObjectURL(blob);link.download=name;link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),15000);
}
export function pdfReport({title,study,views,sequence,settings,legend,comparison,notices}) {
  const ops=[], objects=[];
  function text(x,y,size,value,bold=false,color='0.09 0.20 0.28') {
    ops.push('BT '+color+' rg /'+(bold?'B':'R')+' '+size+' Tf '+x+' '+y+' Td ('+escaped(value)+') Tj ET');
  }
  const rect=(x,y,w,h,color)=>ops.push(color+' rg '+[x,y,w,h].join(' ')+' re f');
  const teal='0.02 0.39 0.37', white='1 1 1';
  rect(0,747,595,95,'0.04 0.14 0.21');
  text(32,813,11,'NEUROSLICE   /   MRI RESEARCH',true,'0.45 0.94 0.83');
  text(32,782,21,title,true,white);
  text(32,761,10,study.shape.join(' x ')+'   /   1 mm LPS   /   '+new Date().toISOString().slice(0,10),false,white);
  const f=study.features;
  ['Whole tumour','Tumour core','Enhancing tumour'].forEach((label,i)=>{
    const x=32+i*179;
    rect(x,664,172,65,'0.91 0.96 0.96');
    text(x+10,707,10,label,true,teal);
    text(x+10,680,17,[f.wt_ml,f.tc_ml,f.et_ml][i].toFixed(3)+' mL',true);
  });
  text(32,641,11,sequence+'   /   '+settings,true);
  const pictures=views.map(({canvas,label},i)=>{
    const x=32+i*179, k=Math.min(170/canvas.width,159/canvas.height);
    const w=canvas.width*k,h=canvas.height*k;
    const copy=document.createElement('canvas');
    copy.width=canvas.width;copy.height=canvas.height;
    const ctx=copy.getContext('2d');
    ctx.fillStyle='#040a10';ctx.fillRect(0,0,copy.width,copy.height);ctx.drawImage(canvas,0,0);
    rect(x,467,172,162,'0.016 0.04 0.06');
    ops.push('q '+[w,0,0,h,x+(172-w)/2,467+(162-h)/2].join(' ')+' cm /I'+i+' Do Q');
    text(x,451,10,label,true);
    const bytes=atob(copy.toDataURL('image/jpeg',.95).split(',')[1]);
    return '<< /Type /XObject /Subtype /Image /Width '+copy.width+' /Height '+copy.height+
      ' /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length '+bytes.length+' >>\nstream\n'+bytes+'\nendstream';
  });
  text(32,432,9,legend);
  text(32,414,10,'Core / WT '+pct(f.tc_over_wt)+'      ET / WT '+pct(f.et_over_wt)+'      Simulated WT (-1 / +1 mm) '+study.contracted.toFixed(2)+' / '+study.expanded.toFixed(2)+' mL');
  if(comparison) {
    text(32,385,12,study.demo?'Illustration only / shifted synthetic reference':'Comparison with supplied reference',true,teal);
    const columns=[36,157,214,286,367,429,493];
    rect(32,350,530,22,'0.9 0.94 0.96');
    ['Region','Dice','Precision','Sensitivity','Extra vox.','Missed vox.','Error mL'].forEach((s,i)=>text(columns[i],357,9,s,true));
    comparison.forEach((r,j)=>[r.name,pct(r.dice),pct(r.precision),pct(r.sensitivity),r.fp,r.fn,r.delta.toFixed(3)]
      .forEach((v,i)=>text(columns[i],334-j*18,9,v)));
    text(32,277,9,'Error = current minus reference volume. N/A = undefined denominator. Metrics use complete 3D masks.');
  } else text(32,374,12,'No comparison reference loaded. Agreement and missed regions are unknown.',true,teal);
  text(32,250,12,'Quality review',true,teal);
  const lines=notices.flatMap(s=>ascii(s).match(/.{1,99}(?:\s|$)/g)||[]);
  lines.slice(0,8).forEach((s,i)=>text(32,232-i*13,9,s));
  if(lines.length>8)text(32,127,9,'See the viewer for further notices.');
  text(32,104,9,'Export labels: 0 background, 1 non-enhancing / necrotic core, 2 peritumoral signal, 4 enhancing tumour.');
  text(32,86,9,study.demo?'Synthetic phantom. No patient or AI inference.':study.provided?'Supplied mask. No model was run by this viewer.':'SegResNet / Fold 00 / epoch 15 / FP32 CPU / raw argmax');
  if(study.provenance.checkpoint_sha256)text(32,70,8,'Checkpoint SHA-256  '+study.provenance.checkpoint_sha256);
  rect(32,52,530,1,'0.73 0.82 0.82');
  text(32,32,10,'Research use only. Verify alignment and labels. Keep this report private.',true,teal);
  const stream=ops.join('\n');
  objects.push('<< /Type /Catalog /Pages 2 0 R >>','<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /R 4 0 R /B 5 0 R >> /XObject << /I0 7 0 R /I1 8 0 R /I2 9 0 R >> >> /Contents 6 0 R >>',
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>','<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>',
    '<< /Length '+stream.length+' >>\nstream\n'+stream+'\nendstream',...pictures);
  let file='%PDF-1.4\n',xref='xref\n0 '+(objects.length+1)+'\n0000000000 65535 f \n';
  objects.forEach((obj,i)=>{
    xref+=String(file.length).padStart(10,'0')+' 00000 n \n';
    file+=(i+1)+' 0 obj\n'+obj+'\nendobj\n';
  });
  const position=file.length;
  file+=xref+'trailer\n<< /Size '+(objects.length+1)+' /Root 1 0 R >>\nstartxref\n'+position+'\n%%EOF\n';
  return new Blob([Uint8Array.from(file,c=>c.charCodeAt(0))],{type:'application/pdf'});
}
