// Exercise browser-side rendering/state transitions without browser automation.
// This catches JS runtime regressions, not visual layout or accessibility issues.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const path=require('node:path');
const staticDir=path.join(__dirname,'../src/rock_tortuosity/static');
const html=fs.readFileSync(path.join(staticDir,'index.html'),'utf8');
const elements={};
const ctx={createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),putImageData(){},fillRect(){},fillText(){}};
for(const [,id] of html.matchAll(/id="([^"]+)"/g))elements[id]={value:'0',hidden:false,disabled:false,textContent:'',events:{},addEventListener(k,fn){this.events[k]=fn;},getContext:()=>ctx,setPointerCapture(){}};
elements.field.value='mask';
const sandbox={document:{getElementById:id=>{assert.ok(elements[id],`missing element ${id}`);return elements[id];}},console};
vm.createContext(sandbox);vm.runInContext(fs.readFileSync(path.join(staticDir,'app.js'),'utf8'),sandbox);
function nested(shape,value){return shape.length?Array.from({length:shape[0]},()=>nested(shape.slice(1),value)):value;}
for(const shape of [[8],[8,5],[8,5,4],[64,64,64]]){
 const payload={result:{shape,axis:0,metric:'face_graph',tortuosity_min:1,tortuosity_mean:1,porosity:1,percolates:true,elapsed_seconds:.01,spanning_porosity:1,spacing:shape.map(()=>1)},preview:{shape,original_shape:shape,strides:shape.map(()=>1),mask:nested(shape,1),distance:nested(shape,2),tortuosity:nested(shape,1)}};
 sandbox.fixture=payload;vm.runInContext("show(fixture,'test volume')",sandbox);
 assert.equal(elements.minimum.textContent,'1.0000');
 assert.equal(elements['volume-figure'].hidden,shape.length!==3);
 for(const field of ['mask','distance','tortuosity']){elements.field.value=field;elements.field.events.change();}
 if(shape.length===3){for(const axis of ['0','1','2']){elements['slice-axis'].value=axis;elements['slice-axis'].events.change();}}
}
console.log('Interface runtime checks passed: 1D/2D/3D, 64³ preview, field and slice changes.');
