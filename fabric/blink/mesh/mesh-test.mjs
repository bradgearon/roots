import assert from "node:assert/strict";
import {FabricScene,FabricInvalidation} from "./mesh-core.mjs";
const n=16384,scene=new FabricScene();
let rows=Array.from({length:n},(_,i)=>({id:i+1,height:12+i%5,color:0xff224466}));
scene.rebuild(rows);
function verify(){
  let y=0;
  for(const r of rows){const p=scene.point(r.id);assert.equal(p.top,y);y+=r.height;assert.equal(p.bottom,y);}
  assert.equal(scene.total(),y);
}
verify();
let seed=1;
function random(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed;}
for(let batch=0;batch<100;batch++){
  const updates=[];
  for(let j=0;j<100;j++){const i=random()%rows.length;const r={...rows[i],height:1+random()%100};rows[i]=r;updates.push(r);}
  const p=scene.update(updates);assert.ok(p.packets.length<=updates.length*5);verify();
}
const old=scene.point(rows[1].id).top;
const first={...rows[0],height:rows[0].height+37};rows[0]=first;
const delta=scene.update([first]);assert.equal(delta.packets.length,5);assert.equal(scene.point(rows[1].id).top,old+37);
rows.splice(0,1);rows.reverse();scene.rebuild(rows);verify();assert.equal(scene.point(first.id),null);
const before=scene.generation;assert.throws(()=>scene.update([{...rows[0],height:0}]));assert.equal(scene.generation,before);
assert.throws(()=>scene.rebuild([rows[0],rows[0]]));verify();
const invalidation=new FabricInvalidation();invalidation.mark(3);invalidation.mark(3);invalidation.structure();
assert.deepEqual(invalidation.drain(),{nodes:[3],topology:true});
assert.deepEqual(invalidation.drain(),{nodes:[],topology:false});
console.log("PASS: 16384 stable IDs, 100 randomized batches, suffix movement, removal/reorder, invalid transactions");
