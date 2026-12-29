"""Create a standalone HTML viewer from the study CSV. No external assets."""

import csv
import json
import sys
from pathlib import Path

TEMPLATE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TACCEL · Query–key execution</title>
<style>
*{box-sizing:border-box}body{background:#f3f5f4;color:#172f3c;margin:0;font:16px/1.5 system-ui}
main{max-width:1040px;margin:auto;padding:42px 18px}header{color:#116856;font-size:13px;letter-spacing:2px;font-weight:750}
h1{font:600 clamp(26px,4vw,40px)/1.2 system-ui;letter-spacing:-1.3px;margin:12px 0}
p{margin:6px 0 14px;max-width:88ch}section,form{padding:20px;background:white;border-radius:14px;margin:18px 0;border:1px solid #dce3e2}
form{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:14px}
label,small{font-size:13px;color:#405867;font-weight:550}
select{display:block;width:100%;border:1px solid #bccaca;border-radius:6px;padding:8px;font:inherit;font-size:15px;color:#102d3b;background:#f8faf9;margin-top:4px}
h2{font-size:22px;margin:0 0 6px}#winner{color:#116856}
.row{margin:15px 0;display:grid;grid-template-columns:minmax(130px,1fr) 2fr minmax(90px,0.7fr);gap:16px;align-items:center}
.row div:last-child{text-align:right;font-variant-numeric:tabular-nums}.track{background:#edf1f3;height:16px;border-radius:4px;overflow:hidden}
.bar{background:#7190a1;height:100%}.top{background:#16856b}.details{background:#e4f3ed;border-radius:8px;padding:13px;margin-top:21px}
footer{font-size:14px;color:#405867}b{font-weight:650}
@media(max-width:520px){.row{grid-template-columns:1fr auto;gap:6px}.track{grid-column:1/3;grid-row:2}main{padding:22px 12px}section,form{padding:14px}}
</style>
<main>
<header>TACCEL &nbsp; / &nbsp; DESIGN STUDY</header>
<h1>Which execution mode fits?</h1>
<p>Estimated query–key cycles for one layer and one stream. Shorter bars mean fewer cycles. The estimates exclude the rest of the decoder.</p>
<form id="controls"></form>
<section aria-live="polite">
<h2 id="winner"></h2><p id="saving"></p>
<div id="bars"></div>
<div class="details" id="details"></div>
</section>
<footer>
<p><b>Normal keys</b> arrive in token order. Array modes transpose them during transfer. The vector path reads them directly.
<b>Prepared keys</b> arrive in each mode’s preferred layout. Preparation is excluded. <b>Resident keys</b> are already on chip for each group.</p>
<p>Overlap is a sensitivity test. It assumes the next group can load while the current group computes. The paired mode needs both weight-buffer ports and cannot use this overlap.</p>
<p>Full and active rows have controller simulations. The vector datapath has a standalone hardware simulation. Partition and paired results are projections. The table models a full key window. A shorter live context does not shrink a fixed transfer.</p>
</footer>
</main>
<script>
const data=__DATA__;
const $=id=>document.getElementById(id);
const fields=[
['heads','Heads',[1,3,4,8,12,16,32],12],
['width','Head width',[16,32,64],64],
['keys','Key window',[16,64,128,256,512,528,768,960],512],
['queries','Queries per head',[1,2,4,8,16],1],
['layout','Key layout',['raw','prepared','resident'],'raw',['Normal keys','Prepared keys','Resident keys']],
['interval','Cycles per read beat',[1,2,4],1,['1','3','5']],
['overlap','Transfer overlap',[0,1],0,['Off','Allowed']]];
const names=['Full rows','Active rows','One-port partitions','Paired rows','Matrix–vector'];
const fmt=v=>v.toLocaleString('en-US');
function render(){
  const resident=$('layout').value==='resident';
  for(const name of ['interval','overlap'])$(name).disabled=resident;
  const id=fields.map(([key])=>resident && key==='interval'?1:resident && key==='overlap'?0:$(key).value).join('/');
  const [values,array,dma,hidden,bytes]=data[id];
  const low=Math.min(...values.map(r=>r[0])), high=Math.max(...values.map(r=>r[0]));
  const baseline=Math.min(values[0][0],values[1][0]);
  const best=names.filter((name,i)=>values[i][0]===low);
  $('winner').textContent=best.join(' / ')+(best.length>1?' · tie':'')+' · '+fmt(low)+' cycles';
  $('saving').textContent=baseline===low?'An existing row policy matches the fastest modeled result.':(100*(1-low/baseline)).toFixed(2)+'% fewer cycles than the best full-row or active-row schedule.';
  $('bars').innerHTML=values.map(([v,g],i)=>'<div class="row"><div><b>'+names[i]+'</b><br><small>Group size '+g+'</small></div><div class="track"><div class="bar '+(v===low?'top':'')+'" style="width:'+100*v/high+'%"></div></div><div>'+fmt(v)+'</div></div>').join('');
  $('details').textContent='Selected schedule · '+fmt(array)+' compute cycles + '+fmt(dma)+' transfer wait cycles − '+fmt(hidden)+' overlapped cycles. Input traffic is '+fmt(bytes)+' bytes.';
}
for(const [key,label,options,initial,captions] of fields){
  const field=document.createElement('label'), menu=document.createElement('select');
  field.textContent=label;menu.id=key;
  options.forEach((v,i)=>menu.add(new Option(captions?captions[i]:v,v,false,v===initial)));
  menu.addEventListener('change',render);field.append(menu);$('controls').append(field);
}
render();
</script></html>
"""


def build(path):
    rows = {}
    with (path / "sweep.csv").open() as f:
        for r in csv.DictReader(f):
            key = "/".join(
                [
                    r[k]
                    for k in ("heads", "width", "keys", "queries", "layout", "interval")
                ]
                + [str(int(r["overlap"] == "True"))]
            )
            bars = [
                [int(r[m]), int(r[m + "_group"])]
                for m in ("full", "active", "partition", "paired", "gemv")
            ]
            components = [
                int(r[k]) for k in ("array", "dma_wait", "overlapped", "read_bytes")
            ]
            assert (
                key not in rows
                and min(v[0] for v in bars) == sum(components[:2]) - components[2]
            )
            rows[key] = [bars, *components]
    if len(rows) != 10920:
        raise ValueError("incomplete grid")
    output = path / "execution-modes.html"
    output.write_text(
        TEMPLATE.replace(
            "__DATA__", json.dumps(rows, separators=(",", ":")).replace("<", "\\u003c")
        )
    )
    return output


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
