// Local-only review of four aligned MRI volumes and an existing segmentation.
import {prepareSurface} from './surface.js';

const limit = 72 * 1024 ** 2;
const atlas = [[-1,0,0,0],[0,-1,0,239],[0,0,1,0],[0,0,0,1]];
const shape = [240, 240, 155];
const [nx, ny, nz] = shape;
const count = nx * ny * nz;
const steps = [ny * nz, nz, 1];
const types = new Map([[2,'Uint8'], [4,'Int16'], [8,'Int32'], [16,'Float32'],
  [64,'Float64'], [256,'Int8'], [512,'Uint16'], [768,'Uint32']]);

function check(ok, message) {
  if (!ok) throw new Error(message);
}

async function unpack(file) {
  check(file.size <= limit, 'One of the files exceeds the 72 MiB limit.');
  const prefix = new Uint8Array(await file.slice(0, 2).arrayBuffer());
  if (prefix[0] !== 31 || prefix[1] !== 139) return file.arrayBuffer();
  const reader = file.stream().pipeThrough(new DecompressionStream('gzip')).getReader();
  const chunks = [];
  let size = 0;
  while (true) {
    const {value, done} = await reader.read();
    if (done) break;
    size += value.length;
    if (size > limit) {
      await reader.cancel();
      throw new Error('Decompressed volume exceeds 72 MiB.');
    }
    chunks.push(value);
  }
  return new Blob(chunks).arrayBuffer();
}

function validateGrid(view) {
  const i16 = n => view.getInt16(n, true);
  const f32 = n => view.getFloat32(n, true);
  const near = (a,b) => Math.abs(a-b) < .0001;
  check(view.byteLength >= 352 && view.getInt32(0,true) === 348 &&
    view.getUint32(344,false) === 0x6e2b3100, 'Choose a little-endian, single-file NIfTI-1 image.');
  check(i16(40) === 3 && shape.every((d,i)=> i16(42+2*i) === d) &&
    (view.getUint8(123)&7) === 2 && shape.every((_,i)=>near(f32(80+i*4),1)),
    'All images must be 240 × 240 × 155 with 1 mm isotropic voxels.');
  const affine = atlas.slice(0,3).flat();
  let valid = i16(252)>0 || i16(254)>0;
  if (i16(254)>0) valid &&= affine.every((v,i)=>near(f32(280+i*4),v));
  if (i16(252)>0) {
    valid &&= near(f32(256),0) && near(f32(260),0) && near(Math.abs(f32(264)),1)
      && f32(76) >= 0 && [0,239,0].every((v,i)=>near(f32(268+i*4),v));
  }
  check(valid, 'Check the LPS atlas origin, orientation and spatial forms for all files.');
}

async function readVolume(file, isMask, support) {
  const view = new DataView(await unpack(file));
  validateGrid(view);
  const bytes = view.getInt16(72,true)/8;
  const type = types.get(view.getInt16(70,true));
  const offset = view.getFloat32(108,true);
  check(type && bytes === Number(type.match(/\d+/)[0])/8 && Number.isInteger(offset)
    && offset>=352 && offset + count*bytes === view.byteLength, 'Invalid voxel type or payload length.');
  const read = view['get'+type].bind(view);
  const scale = view.getFloat32(112,true);
  const slope = Number.isFinite(scale) && scale !== 0 ? scale : 1;
  const intercept = scale && Number.isFinite(scale) ? view.getFloat32(116,true) : 0;
  const data = isMask ? new Uint8Array(count) : new Float32Array(count);
  const samples = [];
  let pos = offset;
  let enhancing = 0;
  let supported = 0;
  for (let z=0; z<nz; z++) for (let y=0; y<ny; y++) for (let x=0; x<nx; x++) {
    const i = (x*ny+y)*nz+z;
    const v = Math.fround(read(pos,true)*slope+intercept);
    pos += bytes;
    if (isMask) {
      check(Number.isInteger(v) && v>=0 && v<=4, 'Mask labels must be 0, 1, 2 and either 3 or 4.');
      if (v>=3) {
        check(!enhancing || enhancing === v, 'The mask mixes enhancing labels 3 and 4.');
        enhancing = v;
      }
      data[i] = v===4 ? 3 : v;
    } else {
      check(Number.isFinite(v),'MRI intensity must be finite.');
      data[i] = v;
      if (v!==0) {
        support[i] = 1;
        if (supported++ % 32 === 0) samples.push(v);
      }
    }
  }
  if (isMask) return data;
  samples.sort((a,b)=>a-b);
  const low = samples[Math.floor(samples.length*.01)];
  const high = samples[Math.floor(samples.length*.99)];
  check(high>low,'The scan has insufficient intensity variation.');
  return Uint8Array.from(data,v=>v===0 ? 0 : Math.max(0,Math.min(255,(v-low)*255/(high-low))));
}

// Exposed voxel faces give an exact, unsmoothed mesh on this 1 mm grid.
function measure(mask, support) {
  const counts = [0,0,0,0];
  const edges = [null,[],[],[]];
  const expanded = mask.slice();
  const sums = [0,0,0];
  let eroded = 0;
  for (let i=0; i<count; i++) {
    const label = mask[i];
    counts[label]++;
    if (!label) continue;
    const xyz = [Math.floor(i/steps[0]),Math.floor(i/nz)%ny,i%nz];
    let interior = true;
    for (let axis=0; axis<3; axis++) {
      sums[axis] += xyz[axis];
      for (const side of [-1,1]) {
        const next = xyz[axis]+side;
        const j = next<0 || next>=shape[axis] ? -1 : i+steps[axis]*side;
        if (!mask[j]) {
          interior = false;
          if (support[j]) expanded[j] = 1;
        }
        if (mask[j]!==label && edges[label].length<=180000) {
          edges[label].push([xyz,axis,side]);
        }
      }
    }
    if (interior) eroded++;
  }
  const warnings = ['Inspect registration and labels visually. A common grid alone cannot establish alignment.'];
  if(mask.some((v,i)=>v && !support[i]))warnings.push("Some labels fall outside nonzero MRI support. Review the boundaries.");
  const meshes = [];
  for (const label of [1,2,3]) {
    const faces = edges[label];
    if (!faces.length) continue;
    if (faces.length>180000) {
      warnings.push('Surface omitted for a fragmented region. Slice measurements remain available.');
      continue;
    }
    const vertices = new Float32Array(faces.length*12);
    const normals = new Float32Array(vertices.length);
    const indices = new Uint32Array(faces.length*6);
    faces.forEach(([xyz,axis,side],n)=>{
      for (let corner=0; corner<4; corner++) {
        const base = 12*n + 3*corner;
        vertices.set(xyz,base);
        vertices[base+axis] += side/2;
        vertices[base+(axis+1)%3] += corner&1 ? .5 : -.5;
        vertices[base+(axis+2)%3] += corner&2 ? .5 : -.5;
        normals[base+axis] = side;
      }
      const k = 4*n;
      indices.set([k,k+1,k+2,k+1,k+2,k+3],6*n);
    });
    meshes.push({vertices,normals,faces:indices,label});
  }
  const wt = count-counts[0], tc = counts[1]+counts[3], et = counts[3];
  if (!wt) warnings.push('This mask is empty. Ratios are undefined.');
  const centre = sums.map((s,i)=>wt ? Math.round(s/wt) : Math.floor(shape[i]/2));
  const features = {wt_ml:wt/1000,tc_ml:tc/1000,et_ml:et/1000,voxel_ml:.001,label_counts:counts,
    tc_over_wt:wt?tc/wt:null,et_over_wt:wt?et/wt:null,log1p_wt_ml:Math.log1p(wt/1000)};
  return {shape,affine:atlas,centre,features,warnings,contracted:eroded/1000,
    expanded:expanded.reduce((s,v)=>s+Number(v>0),0)/1000,
    surfaces:meshes.map(({label})=>({label})),model:prepareSurface(meshes)};
}

export function readReference(file) { return readVolume(file,true,null); }

export async function openStudy(form, progress) {
  const support = new Uint8Array(count);
  const images = [];
  for (const key of ['t1','t1ce','t2','flair','mask']) {
    progress('Reading '+key.toUpperCase()+' on this device…');
    const data = await readVolume(form.get(key),key==='mask',support);
    if (key!=='mask') check(!images.some(a=>a.every((v,i)=>v===data[i])), 'Choose four distinct MRI sequences.');
    images.push(data);
  }
  progress('Building tumour surfaces…');
  await new Promise(resolve=>requestAnimationFrame(resolve));
  return {...measure(images[4],support),images,demo:false,provided:true,
    provenance:{source:'User-supplied segmentation',processing:'Browser only',enhancing:'3 or 4 mapped to 3'}};
}
