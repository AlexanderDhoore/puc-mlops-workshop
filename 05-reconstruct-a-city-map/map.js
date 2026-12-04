const el = id => document.getElementById(id);
const svgNS = "http://www.w3.org/2000/svg";
const names = new Map(), paths = new Map();
const colors = ["#245998","#7eb8dc","#f2f1e8","#edab72","#b84725"];
const thresholds = [-100,-20,20,100];
let values, hours, sequence = 0;
const format = n => n.toLocaleString("en-US", {maximumFractionDigits: 1});
const signed = n => (n > 0 ? "+" : "") + format(n);
function paint() {
  if (!values) return;
  const estimates = values[el("layer").value];
  const gaps = values.actual.map((n,i) => n - estimates[i]);
  values.zones.forEach((zone,i) => {
    const path = paths.get(zone);
    path.setAttribute("fill",colors[thresholds.filter(t => gaps[i] >= t).length]);
    path.classList.toggle("selected",String(zone) === el("zone").value);
    path.querySelector("title").textContent = names.get(zone) + " · " + signed(gaps[i]) + " pickups";
  });
  const i = values.zones.indexOf(Number(el("zone").value));
  el("detail").textContent = format(values.actual[i]) + " recorded − " + format(estimates[i]) + " expected = " + signed(gaps[i]) + " pickups.";
  const ranked = gaps.map((_,i)=>i).sort((a,b)=>Math.abs(gaps[b])-Math.abs(gaps[a]));
  el("results").replaceChildren(...ranked.slice(0,5).map(i=>{
    const row = document.createElement("tr");
    for (const cell of [names.get(values.zones[i]),format(values.actual[i]),format(estimates[i]),signed(gaps[i])]) row.insertCell().textContent=cell;
    return row;
  }));
}
async function refresh() {
  const request = ++sequence;
  try {
    const hour = el("hour").value;
    if (!hours.has(hour)) throw Error("Choose a whole hour in November or December. November 3 at 01:00 occurs twice and is excluded.");
    const response = await fetch("/anomalies?hour="+encodeURIComponent(hour));
    if (!response.ok) throw Error((await response.json()).detail);
    const data = await response.json();
    if (request !== sequence) return;
    values = data;
    paint();
    el("status").textContent="";
  } catch(e) {
    if(request === sequence) {
      values = null;
      paths.forEach(p=>{p.setAttribute("fill","#ddd"); p.querySelector("title").textContent="";});
      el("results").replaceChildren(); el("detail").textContent=""; el("status").textContent=e.message;
    }
  }
}
async function start() {
  const [geo, available] = await Promise.all(["/zones","/hours"].map(async url => (await fetch(url)).json()));
  hours = new Set(available);
  const bounds = [Infinity, Infinity, -Infinity, -Infinity];
  for (const f of geo.features) {
    const id = Number(f.id);
    const polygons = f.geometry.type === "Polygon" ? [f.geometry.coordinates] : f.geometry.coordinates;
    const outline = polygons.flatMap(poly => poly.map(ring => ring.map(([lon,lat],i) => {
      const x = (lon+74)*760, y = (41-lat)*1000;
      bounds[0]=Math.min(bounds[0],x); bounds[1]=Math.min(bounds[1],y);
      bounds[2]=Math.max(bounds[2],x); bounds[3]=Math.max(bounds[3],y);
      return (i ? "L":"M")+x.toFixed(2)+" "+y.toFixed(2);
    }).join("")+"Z")).join("");
    const path = document.createElementNS(svgNS,"path");
    path.setAttribute("d",outline); path.setAttribute("fill-rule","evenodd");
    path.dataset.zone = id; path.append(document.createElementNS(svgNS,"title"));
    path.addEventListener("click",() => {el("zone").value = id; paint();});
    el("map").append(path); paths.set(id,path); names.set(id,f.properties.name);
  }
  el("map").setAttribute("viewBox",[bounds[0]-5,bounds[1]-5,bounds[2]-bounds[0]+10,bounds[3]-bounds[1]+10].join(" "));
  for (const [id,name] of [...names].sort((a,b)=>a[1].localeCompare(b[1]))) el("zone").add(new Option(name+" ("+id+")",id));
  el("zone").value = 138;
  el("legend").textContent = "Pickup gap ";
  ["< −100","−100 to < −20","−20 to < 20","20 to < 100","100+"].forEach((label,i)=>{
    const chip=document.createElement("i"); chip.style.background=colors[i]; el("legend").append(chip,label);
  });
  el("hour").onchange=refresh; el("layer").onchange=paint; el("zone").onchange=paint;
  await refresh();
}
start().catch(e=>{el("status").textContent=e.message;});
