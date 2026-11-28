import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {solve,phantom,segment,parseNpy,decodeRle} from '../solver.js';

test('straight, blocked and no diagonal leaks in every dimension',()=>{
  for(const ndim of [1,2,3])for(const method of ['bfs','dijkstra','fmm']){
    const straight=phantom('straight',ndim,9),blocked=phantom('blocked',ndim,9);
    assert.equal(solve({mask:straight.values,shape:straight.shape,method}).result.tortuosity_min,1);
    assert.equal(solve({mask:blocked.values,shape:blocked.shape,method}).result.percolates,false);
  }
  assert.equal(solve({mask:Uint8Array.from([1,0,0,1]),shape:[2,2]}).result.percolates,false);
});
test('all browser maps match Python reference fields across axes and spacing',()=>{
  const fixtures=JSON.parse(fs.readFileSync(new URL('./python-reference.json',import.meta.url)));
  for(const sample of fixtures){const actual=solve({...sample,mask:Uint8Array.from(sample.mask)});
    actual.distance.forEach((x,k)=>sample.distance[k]===null?assert.equal(x,Infinity):assert.ok(Math.abs(x-sample.distance[k])<1e-8,`${sample.method}, voxel ${k}`));
    for(const key of ['tortuosity_min','tortuosity_mean','spanning_porosity','porosity','reachable_outlet_fraction'])assert.ok(actual.result[key]===sample.result[key]||Math.abs(actual.result[key]-sample.result[key])<1e-8,key);
    assert.equal(actual.result.percolates,sample.result.percolates);
  }
});
test('reconstructed graph path is face-adjacent and has the reported physical length',()=>{
  const sample=phantom('bend',2,24),answer=solve({mask:sample.values,shape:sample.shape,method:'dijkstra',spacing:[2,3]});
  assert.ok(answer.path.length>0);let length=0;
  for(let k=1;k<answer.path.length;k++){const step=Math.abs(answer.path[k]-answer.path[k-1]);assert.ok(step===1||step===24);length+=step===1?3:2;}
  assert.ok(Math.abs(length/(23*2)-answer.result.tortuosity_min)<1e-12);
});
test('FMM point-source error decreases on grid refinement',()=>{
  const errors=[];for(const n of [9,17,33]){const mask=new Uint8Array(n*n).fill(1);mask.fill(0,1,n);const a=solve({mask,shape:[n,n],spacing:[1/(n-1),1/(n-1)],method:'fmm'});errors.push(Math.abs(a.distance.at(-1)-Math.SQRT2));}
  assert.ok(errors[2]<errors[1]&&errors[1]<errors[0]&&errors[2]<.09);
});
test('segmentation and input validation preserve phase meaning',()=>{
  assert.deepEqual([...segment([0,255],127.5,'low')],[1,0]);
  assert.throws(()=>segment([0,255]),/threshold/);assert.throws(()=>segment([NaN]),/finite/);
  assert.throws(()=>solve({mask:[1,1],shape:[2],axis:1}),/axis/);
  assert.throws(()=>solve({mask:[1,1,1,1],shape:[2,2],spacing:[1,2]}),/Dijkstra/);
  assert.throws(()=>solve({mask:[1,1,1,1],shape:[2,2],spacing:[1,NaN]}),/spacing/);
});
test('NPY reads little/big endian and rejects missing values, objects and Fortran order',()=>{
  function npy(descr,values,fortran=false){let h=`{'descr': '${descr}', 'fortran_order': ${fortran?'True':'False'}, 'shape': (${values.length},), }\n`;const width=Number(descr.slice(2))||1,b=new Uint8Array(10+h.length+values.length*width);b.set([147,78,85,77,80,89,1,0,h.length&255,h.length>>8]);b.set(new TextEncoder().encode(h),10);const v=new DataView(b.buffer);values.forEach((x,k)=>width===2?v.setUint16(10+h.length+k*2,x,descr[0]!=='>'):v.setUint8(10+h.length+k,x));return b.buffer;}
  for(const dtype of ['<u2','>u2'])assert.deepEqual([...parseNpy(npy(dtype,[0,255])).values],[0,255]);
  assert.throws(()=>parseNpy(npy('|u1',[0,1],true)),/C order/);
  assert.throws(()=>parseNpy(npy('|O1',[0,1])),/real scalar/);
  assert.throws(()=>parseNpy(npy('|u1',[0,1]).slice(0,-1)),/Truncated/);
});
test('published crop RLE is valid and remains connected',()=>{
  const data=JSON.parse(fs.readFileSync(new URL('../assets/model300-crop48.json',import.meta.url)));
  const a=decodeRle(data),r=solve({mask:a.values,shape:a.shape}).result;
  assert.equal(r.percolates,true);assert.ok(r.tortuosity_mean>1);
  assert.throws(()=>decodeRle({shape:[2],first:1,runs:[3]}),/run/);
});
