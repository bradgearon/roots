// Fabric Render: persistent GPU points + sparse mutation packets.
// The GPU resolves a row's top from a Fenwick prefix in the vertex stage.
// Compute updates the record and the log(n) dependent prefix entries atomically.
const updateWGSL=`
struct Packet {slot:u32, height:u32, color:u32, delta:i32, generation:u32,}
struct Limits {n:u32, count:u32, pad0:u32, pad1:u32,}
@group(0) @binding(0) var<storage,read_write> records:array<vec4<u32>>;
@group(0) @binding(1) var<storage,read_write> tree:array<atomic<i32>>;
@group(0) @binding(2) var<storage,read> packets:array<Packet>;
@group(0) @binding(3) var<uniform> limits:Limits;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid:vec3<u32>){
 if(gid.x>=limits.count){return;}
 let p=packets[gid.x]; if(p.slot>=limits.n){return;}
 let old=records[p.slot];
 records[p.slot]=vec4<u32>(p.height,p.color,old.z,p.generation);
 if(p.delta==0){return;}
 var i=p.slot+1u;
 loop {if(i>limits.n){break;} atomicAdd(&tree[i],p.delta);i=i+(i&(~i+1u));}
}
`;
const renderWGSL=`
struct View {height:f32, scroll:f32, pad0:f32, pad1:f32,}
@group(0) @binding(0) var<storage,read> records:array<vec4<u32>>;
@group(0) @binding(1) var<storage,read> tree:array<i32>;
@group(0) @binding(2) var<uniform> view:View;
struct Out {@builtin(position) pos:vec4<f32>,@location(0) color:vec4<f32>,}
fn top(slot:u32)->i32{
 var i=slot;var y=0;
 loop{if(i==0u){break;}y+=tree[i];i=i&(i-1u);}
 return y;
}
@vertex fn vs(@builtin(vertex_index) v:u32,@builtin(instance_index) slot:u32)->Out{
 let corners=array<vec2<f32>,6>(vec2<f32>(0,0),vec2<f32>(1,0),vec2<f32>(0,1),vec2<f32>(0,1),vec2<f32>(1,0),vec2<f32>(1,1));
 let r=records[slot];let q=corners[v];
 let whole=i32(floor(view.scroll));
 let y=f32(top(slot)-whole)+q.y*f32(r.x)-(view.scroll-f32(whole));
 var o:Out;o.pos=vec4<f32>(q.x*2.0-1.0,1.0-y*2.0/view.height,0,1);
 let c=r.y;o.color=vec4<f32>(f32(c&255u),f32((c>>8u)&255u),f32((c>>16u)&255u),255.0)/255.0;
 return o;
}
@fragment fn fs(in:Out)->@location(0) vec4<f32>{return in.color;}
`;
export class FabricRender {
  static async create(canvas,onLoss){
    if(!navigator.gpu)throw new Error("WebGPU unavailable");
    const adapter=await navigator.gpu.requestAdapter({powerPreference:"high-performance"});
    if(!adapter)throw new Error("No WebGPU adapter");
    const device=await adapter.requestDevice();
    const r=new FabricRender(canvas,device);
    device.lost.then(info=>onLoss(info.message||"Device lost"));
    device.addEventListener("uncapturederror",e=>onLoss(e.error.message));
    device.pushErrorScope("validation");
    const cs=device.createShaderModule({code:updateWGSL}),rs=device.createShaderModule({code:renderWGSL});
    for(const s of [cs,rs]){const info=await s.getCompilationInfo();const errors=info.messages.filter(m=>m.type==="error");if(errors.length)throw new Error(errors.map(m=>m.message).join("\n"));}
    r.compute=await device.createComputePipelineAsync({layout:"auto",compute:{module:cs,entryPoint:"main"}});
    r.pipeline=await device.createRenderPipelineAsync({layout:"auto",vertex:{module:rs,entryPoint:"vs"},fragment:{module:rs,entryPoint:"fs",targets:[{format:r.format}]},primitive:{topology:"triangle-list"}});
    const error=await device.popErrorScope();if(error)throw new Error(error.message);
    return r;
  }
  constructor(canvas,device){
    this.canvas=canvas;this.d=device;this.context=canvas.getContext("webgpu");if(!this.context)throw new Error("No WebGPU canvas");
    this.format=navigator.gpu.getPreferredCanvasFormat();this.context.configure({device,format:this.format,alphaMode:"opaque"});
    this.records=this.buffer(65536*16,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
    this.tree=this.buffer(65537*4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
    this.packets=this.buffer(65536*20,GPUBufferUsage.STORAGE);
    this.limits=this.buffer(16,GPUBufferUsage.UNIFORM);this.view=this.buffer(16,GPUBufferUsage.UNIFORM);
    this.n=0;this.bytes=0;this.submissions=0;
  }
  buffer(size,usage){return this.d.createBuffer({size,usage:usage|GPUBufferUsage.COPY_DST});}
  binding(p,bufs){return this.d.createBindGroup({layout:p.getBindGroupLayout(0),entries:bufs.map((buffer,binding)=>({binding,resource:{buffer}}))});}
  groups(){
    if(!this.cg){this.cg=this.binding(this.compute,[this.records,this.tree,this.packets,this.limits]);this.rg=this.binding(this.pipeline,[this.records,this.tree,this.view]);}
  }
  rebuild(snapshot){this.n=snapshot.records.length/4;const q=this.d.queue;if(this.n)q.writeBuffer(this.records,0,snapshot.records);q.writeBuffer(this.tree,0,snapshot.tree);this.bytes+=snapshot.records.byteLength+snapshot.tree.byteLength;}
  async verify(expectedRecords,expectedTree){
    const d=this.d,recordBytes=expectedRecords.byteLength,treeBytes=expectedTree.byteLength;
    if(expectedRecords.length!==this.n*4||expectedTree.length!==this.n+1)throw new Error("Snapshot size mismatch");
    const read=d.createBuffer({size:recordBytes+treeBytes,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    try{
      const enc=d.createCommandEncoder();
      if(recordBytes)enc.copyBufferToBuffer(this.records,0,read,0,recordBytes);
      enc.copyBufferToBuffer(this.tree,0,read,recordBytes,treeBytes);
      d.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const bytes=read.getMappedRange(),records=new Uint32Array(bytes,0,expectedRecords.length),tree=new Int32Array(bytes,recordBytes,expectedTree.length);
      let mismatches=0;
      for(let i=0;i<records.length;i++)mismatches+=records[i]!==expectedRecords[i];
      for(let i=0;i<tree.length;i++)mismatches+=tree[i]!==expectedTree[i];
      return {records:expectedRecords.length/4,checked_words:records.length+tree.length,mismatches};
    }finally{read.destroy();}
  }
  draw(packets,scroll){
    this.groups();
    const d=this.d,q=d.queue,c=this.canvas;
    const height=c.clientHeight,width=c.clientWidth;if(!height||!width)return false;
    const w=Math.max(1,Math.round(width*devicePixelRatio)),h=Math.max(1,Math.round(height*devicePixelRatio));
    if(w>d.limits.maxTextureDimension2D||h>d.limits.maxTextureDimension2D)throw new Error("Canvas too large");
    if(c.width!==w)c.width=w;if(c.height!==h)c.height=h;
    const enc=d.createCommandEncoder();
    if(packets.length){
      q.writeBuffer(this.packets,0,packets);q.writeBuffer(this.limits,0,new Uint32Array([this.n,packets.length/5,0,0]));
      this.bytes+=packets.byteLength+16;
      const pass=enc.beginComputePass();pass.setPipeline(this.compute);pass.setBindGroup(0,this.cg);pass.dispatchWorkgroups(Math.ceil(packets.length/5/64));pass.end();
    }
    q.writeBuffer(this.view,0,new Float32Array([height,scroll,0,0]));this.bytes+=16;
    const pass=enc.beginRenderPass({colorAttachments:[{view:this.context.getCurrentTexture().createView(),clearValue:{r:.05,g:.07,b:.1,a:1},loadOp:"clear",storeOp:"store"}]});
    pass.setPipeline(this.pipeline);pass.setBindGroup(0,this.rg);pass.draw(6,this.n);pass.end();q.submit([enc.finish()]);this.submissions++;return true;
  }
}
