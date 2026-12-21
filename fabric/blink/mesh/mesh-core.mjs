// Reference compiler for an explicitly constrained single-column box flow.
// No DOM reads or GPU APIs here. IDs belong to the caller's document lifetime.
export class FabricInvalidation {
  constructor(){this.pending=new Set();this.topology=false;}
  mark(node){this.pending.add(node);}
  structure(){this.topology=true;}
  drain(){const batch={nodes:[...this.pending],topology:this.topology};this.pending.clear();this.topology=false;return batch;}
}
const MAX_ROWS=65536, MAX_HEIGHT=4096;
function check(row){
  if(!Number.isInteger(row.id)||row.id<=0||row.id>0xffffffff||
     !Number.isInteger(row.height)||row.height<1||row.height>MAX_HEIGHT||
     !Number.isInteger(row.color)||row.color<0||row.color>0xffffffff)
    throw new Error("Unsupported mesh box");
}
export class FabricLayout {
  constructor(heights){
    this.n=heights.length;
    this.tree=new Int32Array(this.n+1);
    // O(n) construction of a Fenwick tree.
    for(let i=1;i<=this.n;i++){this.tree[i]+=heights[i-1];const j=i+(i&-i);if(j<=this.n)this.tree[j]+=this.tree[i];}
  }
  add(index,delta){for(let i=index+1;i<=this.n;i+=i&-i)this.tree[i]+=delta;}
  prefix(index){let sum=0;for(let i=index;i>0;i-=i&-i)sum+=this.tree[i];return sum;}
}
export class FabricScene {
  constructor(){this.generation=0;this.rows=[];this.slots=new Map();this.layout=new FabricLayout([]);}
  next(){if(this.generation===0xffffffff)throw new Error("Generation exhausted; recreate document");return ++this.generation;}
  rebuild(rows){
    if(rows.length>MAX_ROWS)throw new Error("Mesh capacity exceeded");
    const slots=new Map();
    for(let i=0;i<rows.length;i++){check(rows[i]);if(slots.has(rows[i].id))throw new Error("Duplicate node ID");slots.set(rows[i].id,i);}
    const gen=this.next();
    this.rows=rows.map(r=>({...r,generation:gen}));this.slots=slots;
    this.layout=new FabricLayout(rows.map(r=>r.height));
    return {generation:gen,records:this.pack(),tree:this.layout.tree.slice()};
  }
  pack(){const out=new Uint32Array(this.rows.length*4);this.rows.forEach((r,i)=>out.set([r.height,r.color,r.id,r.generation],i*4));return out;}
  update(changes){
    // Validate and deduplicate the whole transaction before changing state.
    const latest=new Map();
    for(const r of changes){check(r);if(!this.slots.has(r.id))throw new Error("Unknown node: topology rebuild required");latest.set(r.id,r);}
    const changed=[...latest.values()].filter(r=>{const old=this.rows[this.slots.get(r.id)];return old.height!==r.height||old.color!==r.color;});
    if(!changed.length)return {generation:this.generation,packets:new Int32Array(0)};
    const gen=this.next(),packets=new Int32Array(changed.length*5);
    changed.forEach((r,k)=>{
      const i=this.slots.get(r.id),old=this.rows[i],delta=r.height-old.height;
      this.rows[i]={...r,generation:gen};this.layout.add(i,delta);
      packets.set([i,r.height,r.color,delta,gen],k*5);
    });
    return {generation:gen,packets};
  }
  point(id){const i=this.slots.get(id);if(i===undefined)return null;const y=this.layout.prefix(i);return {id,slot:i,top:y,bottom:y+this.rows[i].height};}
  total(){return this.layout.prefix(this.rows.length);}
}
