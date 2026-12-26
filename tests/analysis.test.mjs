import test from 'node:test';
import assert from 'node:assert/strict';
import {compare, demoReference, errorClass, quality, nifti} from '../docs/analysis.js';

test('WT, TC and ET use the registered four classes',()=>{
  const rows=compare([1,2,3,0,2],[1,3,2,3,0],[1,1,5]);
  assert.deepEqual(rows.map(r=>[r.tp,r.fp,r.fn]),[[3,1,1],[1,1,2],[0,1,2]]);
  assert.equal(rows[0].dice,.75);
  assert.equal(rows[1].precision,.5);
  assert.equal(rows[1].sensitivity,1/3);
  assert.equal(rows[1].delta,-.001);
  assert.equal(rows[0].worst,3);
  assert.equal(errorClass(3,1,2),1);
  assert.equal(errorClass(2,1,1),2);
  assert.equal(errorClass(3,2,0),3);
});
test('undefined empty denominators and one-empty Dice',()=>{
  const [wt,tc,et]=compare([1],[0],[1,1,1]);
  assert.equal(wt.dice,0);
  assert.equal(tc.sensitivity,null);
  assert.equal(et.dice,null);
  assert.equal(et.precision,null);
  assert.equal(et.worst,null);
  assert.equal(compare([0],[3],[1,1,1])[2].sensitivity,0);
});
test('reject mixed dimensions and external labels before comparing',()=>{
  assert.throws(()=>compare([2],[2,0],[1,1,1]));
  assert.throws(()=>compare([4],[3],[1,1,1]));
  assert.throws(()=>compare([-1],[3],[1,1,1]));
});
test('simulated shift has no wraparound or source mutation',()=>{
  const p=new Uint8Array(14);p[13]=3;p[0]=1;
  const r=demoReference(p,[7,1,2]);
  assert.equal(p[13],3);assert.equal(r[3],3);
  assert.equal(r.reduce((a,b)=>a+b),3);
});
test('QC counts 26-connected islands, edge contact and missing labels',()=>{
  const p=new Uint8Array(125),shape=[5,5,5];
  assert.match(quality(p,shape).join(),/Empty/);
  p[31]=1;p[62]=1;
  assert.equal(quality(p,shape).length,1);
  p[124]=3;
  assert.match(quality(p,shape).join(),/2 separate regions. 0.001 mL/);
  assert.match(quality(p,shape).join(),/edge/);
});
test('NIfTI orientation, output labels and x-fastest voxel order',()=>{
  const a=[[-1,0,0,0],[0,-1,0,239],[0,0,1,0],[0,0,0,1]];
  const bytes=nifti([0,3,2,1],[2,1,2],a);
  assert.deepEqual([...bytes.slice(352)],[0,2,4,1]);
  assert.equal(new DataView(bytes.buffer).getFloat32(308,true),239);
  assert.throws(()=>nifti([0],[1,1,1],null));
  assert.throws(()=>nifti([4],[1,1,1],a));
  a[0][0]=1;
  assert.throws(()=>nifti([0],[1,1,1],a));
});
