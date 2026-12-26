// Internal labels are 0,1,2,3. Each bit represents membership of WT, TC or ET.
const membership = [0, 3, 1, 7];
export const regionNames = ['Whole tumour','Tumour core','Enhancing tumour'];
export const errorColors = [null,[255,172,69],[255,84,144],[58,218,192]];
export function errorClass(pred, ref, region) {
  return ((membership[pred] >> region)&1) + 2*((membership[ref] >> region)&1);
}
export function compare(pred, ref, shape) {
  const [nx,ny,nz]=shape;
  if (pred.length!==ref.length || pred.length!==nx*ny*nz) throw Error('Mask dimensions differ.');
  const rows=regionNames.map(name=>({name,tp:0,fp:0,fn:0,slices:new Uint32Array(nz)}));
  for(let i=0;i<pred.length;i++){
    const p=pred[i],r=ref[i];
    if(!Number.isInteger(p)||!Number.isInteger(r)||p<0||r<0||p>3||r>3) throw Error('Invalid internal label.');
    if(!p&&!r)continue;
    for(let j=0;j<3;j++){
      const c=errorClass(p,r,j), row=rows[j];
      if(c===3)row.tp++;
      if(c===1)row.fp++;
      if(c===2)row.fn++;
      if(c===1||c===2)row.slices[i%nz]++;
    }
  }
  return rows.map(({name,tp,fp,fn,slices})=>{
    const den=2*tp+fp+fn;
    const max=Math.max(...slices);
    return {name,tp,fp,fn,dice:den?2*tp/den:null,precision:tp+fp?tp/(tp+fp):null,
      sensitivity:tp+fn?tp/(tp+fn):null,delta:(fp-fn)/1000,
      worst:max?slices.indexOf(max):null};
  });
}
// A shifted version of the phantom mask illustrates discrepancies. No network was run.
export function demoReference(mask,[nx,ny,nz]) {
  const ref=new Uint8Array(mask.length),stride=ny*nz;
  for(let i=0;i<(nx-5)*stride;i++)ref[i]=mask[i+5*stride];
  return ref;
}
// Count 26-connected foreground islands. Disconnection alone is not proof of an error.
export function quality(mask,[nx,ny,nz]) {
  const counts=new Uint32Array(4),stride=ny*nz;
  let edge=false;
  for(let i=0;i<mask.length;i++){
    const v=mask[i]; counts[v]++;
    if(v && (i<stride || i>=mask.length-stride || i%stride<nz || i%stride>=stride-nz || i%nz===0 || i%nz===nz-1))edge=true;
  }
  const size=mask.length-counts[0];
  if(!size)return ['Empty mask. Verify the inputs and inspect all sequences.'];
  const warnings=[];
  if(!counts[3])warnings.push('No enhancing label present. Verify the label mapping and review T1ce.');
  if(edge)warnings.push('The mask touches a volume edge. Inspect the field of view.');
  const visited=new Uint8Array(mask.length),queue=new Uint32Array(size);
  let largest=0,components=0;
  for(let i=0;i<mask.length;i++){
    if(!mask[i]||visited[i]) continue;
    components++;
    let head=0,tail=1; queue[0]=i; visited[i]=1;
    while(head<tail){
      const q=queue[head++],x=Math.floor(q/stride),y=Math.floor(q/nz)%ny,z=q%nz;
      for(let u=Math.max(0,x-1);u<=Math.min(nx-1,x+1);u++)
        for(let v=Math.max(0,y-1);v<=Math.min(ny-1,y+1);v++)
          for(let w=Math.max(0,z-1);w<=Math.min(nz-1,z+1);w++){
            const next=u*stride+v*nz+w;
            if(mask[next]&&!visited[next]){visited[next]=1;queue[tail++]=next}
          }
    }
    largest=Math.max(largest,tail);
  }
  if(components>1)warnings.push(components.toLocaleString()+' separate regions. '+((size-largest)/1000).toFixed(3)+' mL outside the largest. Check for missed connections or extra predictions.');
  return warnings;
}

// Single-file NIfTI-1. Write fresh metadata and x-fastest voxels, never the input header.
// Both accepted grids are 1 mm LPS, with a 180 degree rotation around Z.
export function nifti(mask,shape,affine) {
  const [nx,ny,nz]=shape;
  if(mask.length!==nx*ny*nz || !affine || ![-1,-1,1].every((d,i)=>
    affine[i].slice(0,3).every((v,j)=>v===(i===j?d:0)) && Number.isFinite(affine[i][3])))
    throw Error('Export requires the original 1 mm LPS grid.');
  const buf=new ArrayBuffer(352+mask.length), dv=new DataView(buf), a=new Uint8Array(buf);
  const i16=(p,v)=>dv.setInt16(p,v,true), f32=(p,v)=>dv.setFloat32(p,v,true);
  dv.setInt32(0,348,true);
  [3,nx,ny,nz,1,1,1,1].forEach((v,i)=>i16(40+i*2,v));
  i16(68,1002);i16(70,2);i16(72,8);
  for(let i=0;i<8;i++)f32(76+i*4,1);
  f32(108,352);f32(112,1);a[123]=2;i16(252,1);i16(254,1);f32(264,1);
  for(let i=0;i<3;i++){
    f32(268+4*i,affine[i][3]);
    for(let j=0;j<4;j++)f32(280+16*i+4*j,affine[i][j]);
  }
  a.set([110,43,49,0],344);
  let pos=352;
  for(let z=0;z<nz;z++)for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){
    const v=mask[(x*ny+y)*nz+z];
    if(!Number.isInteger(v)||v<0||v>3)throw Error('Invalid mask label.');
    a[pos++]=v===3?4:v;
  }
  return a;
}
