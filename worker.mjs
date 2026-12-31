import * as ort from "./ort.wasm.min.mjs";
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL(".", self.location.href).href;
const size = 224, area = size * size;
const session = ort.InferenceSession.create("./unfake.onnx", {executionProviders:["wasm"]});
session.then(()=>postMessage({ready:true}),()=>postMessage({error:"Model failed to load. Refresh to retry."}));

function offsets(length) {
  const end = Math.max(0,length-size), steps = Math.ceil(end/180);
  return Array.from({length:steps+1},(_,i)=>{
    const value = i*end/(steps || 1);
    // Match NumPy's nearest-even rounding at half pixels.
    return value%1===0.5 ? Math.round(value/2)*2 : Math.round(value);
  });
}
function reflect(i,n) {
  if(n===1) return 0;
  const period = 2*(n-1), j = Math.abs(i)%period;
  return Math.min(j,period-j);
}
async function scoreRow(model,pixels,width,height,xs,y) {
  const dx=Math.max(0,Math.floor((size-width)/2)), dy=Math.max(0,Math.floor((size-height)/2));
  const data = new Uint8Array(xs.length*area*3);
  xs.forEach((x,k)=>{
    let idx=k*area*3;
    for(let v=0;v<size;v++) {
      const row = reflect(y+v-dy,height)*width;
      for(let u=0;u<size;u++,idx++) {
        const p=4*(row+reflect(x+u-dx,width));
        data[idx]=pixels[p];
        data[idx+area]=pixels[p+1];
        data[idx+2*area]=pixels[p+2];
      }
    }
  });
  const images=new ort.Tensor("uint8",data,[xs.length,3,size,size]);
  const {logits}=await model.run({images});
  const values = Array.from(logits.data,z=>1/(1+Math.exp(-z)));
  logits.dispose();
  images.dispose();
  return values;
}
async function predict(file) {
  const model = await session;
  const image = await createImageBitmap(file);
  const longest = Math.max(image.width,image.height);
  if(image.width*image.height>20000000 || longest>32*Math.min(image.width,image.height)) {
    image.close();
    throw new RangeError();
  }
  const scale = Math.min(1,1800/longest);
  const width = Math.round(image.width*scale), height = Math.round(image.height*scale);
  const ctx = new OffscreenCanvas(width,height).getContext("2d");
  ctx.imageSmoothingQuality="high";
  ctx.drawImage(image,0,0,width,height);
  // Use the original pixels for the comparison even when the heatmap is resized.
  const cw=Math.min(size,image.width), ch=Math.min(size,image.height);
  const center=new OffscreenCanvas(cw,ch).getContext("2d");
  center.drawImage(image,Math.floor((image.width-cw)/2),Math.floor((image.height-ch)/2),cw,ch,0,0,cw,ch);
  image.close();
  const [center_score]=await scoreRow(model,center.getImageData(0,0,cw,ch).data,cw,ch,[0],0);
  const pixels = ctx.getImageData(0,0,width,height).data;
  const xs=offsets(width), ys=offsets(height), scores=[];
  for(const y of ys) {
    scores.push(await scoreRow(model,pixels,width,height,xs,y));
    postMessage({progress:scores.length*xs.length,total:xs.length*ys.length});
  }
  const all=scores.flat(), ai_votes=all.filter(s=>s>=0.5).length,real_votes=all.length-ai_votes;
  return {verdict:ai_votes===real_votes?"inconclusive":ai_votes>real_votes?"ai":"real",
    center_score, center_verdict: center_score>=0.5?"ai":"real",
    ai_score:all.reduce((a,b)=>a+b,0)/all.length, ai_votes,real_votes,
    heatmap:{xs,ys,width,height,size,scores,resized:scale<1}};
}
self.onmessage=async ({data})=>{
  try {postMessage({prediction:await predict(data)})}
  catch(e){postMessage({error:e instanceof RangeError?"Choose an image up to 20 MP and 32:1 in either direction.":"Could not analyze this image. Try a smaller JPEG or PNG."})}
};
