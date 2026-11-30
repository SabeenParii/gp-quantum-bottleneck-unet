const {chromium}=require('playwright');
(async()=>{const b=await chromium.launch();const p=await b.newPage({viewport:{width:1600,height:+process.argv[4]||800},deviceScaleFactor:2});
const n=process.argv[2];await p.goto('file://'+process.cwd()+'/'+n+'.html');await p.waitForTimeout(300);
await (await p.$('#fig')).screenshot({path:n+'.png'});
await p.pdf({path:n+'.pdf',width:'1600px',height:(process.argv[3]||800)+'px',printBackground:true,pageRanges:'1'});await b.close();})();
