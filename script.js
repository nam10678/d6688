let historySeq=[];let tieModel=null;let pbModels=[];
async function loadModels(){
  tieModel=await tf.loadLayersModel("./model/tfjs_tie/model.json");
  for(let i=1;i<=3;i++){pbModels.push(await tf.loadLayersModel(`./model/tfjs_pb_${i}/model.json`));}
}
function encode(l){return l==="P"?[1,0,0]:l==="B"?[0,1,0]:[0,0,1];}
async function predictNext(){
  if(historySeq.length<5)return;
  const seq=historySeq.slice(-5).map(encode);const x=tf.tensor([seq]);
  const tieProb=(await tieModel.predict(x).data())[0];
  if(tieProb>=0.5){updateUI("Tie",tieProb);x.dispose();return;}
  let probs=[];for(let m of pbModels){probs.push((await m.predict(x).data())[0]);}
  const avg=probs.reduce((a,b)=>a+b,0)/probs.length;const label=avg>=0.5?"Player":"Banker";
  updateUI(label,label==="Player"?avg:1-avg);x.dispose();
}
function updateUI(label,conf){
  document.getElementById("result").textContent="Dự đoán: "+label;
  document.getElementById("winrate").textContent=Math.round(conf*100)+"%";
  document.getElementById("circle").style.borderColor=label==="Player"?"#007bff":label==="Banker"?"#dc3545":"#6c757d";
}
function updateHistory(){let h=document.getElementById("history");h.innerHTML="";
  for(let c of historySeq){let s=document.createElement("span");s.textContent=c;s.className=c;h.appendChild(s);}
}
function setup(){
  document.getElementById("btnP").onclick=()=>{historySeq.push("P");updateHistory();predictNext();};
  document.getElementById("btnB").onclick=()=>{historySeq.push("B");updateHistory();predictNext();};
  document.getElementById("btnT").onclick=()=>{historySeq.push("T");updateHistory();predictNext();};
  document.getElementById("btnReset").onclick=()=>{historySeq=[];updateHistory();
    document.getElementById("result").textContent="Chưa có dự đoán";
    document.getElementById("winrate").textContent="--%";
    document.getElementById("circle").style.borderColor="#444";};
}
window.onload=async()=>{await loadModels();setup();};
