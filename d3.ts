import { AutoModelForSequenceClassification, AutoTokenizer, env } from '@huggingface/transformers';
env.cacheDir='.cache/transformers';
const m='Xenova/bge-reranker-base';
const tok=await AutoTokenizer.from_pretrained(m);
const model=await AutoModelForSequenceClassification.from_pretrained(m,{dtype:'fp32'});
const q='نظام ألفا فولد خد جائزة نوبل في الكيمياء سنة كام؟';
const good='ففي البحث العلمي، تمكّن نظام «ألفا فولد» من التنبؤ بالبنية ثلاثية الأبعاد لعدد هائل من البروتينات، وهو إنجاز نال عنه مطوّروه نصف جائزة نوبل في الكيمياء سنة 2024. وفي الحياة اليومية، يدخل الذكاء الاصطناعي في المساعدات الصوتية، وأنظمة التوصية في منصات البث والتلفزيون.';
const bad='تشمل الأهداف التقليدية لأبحاث الذكاء الاصطناعي التعلّمَ والاستدلال وتمثيل المعرفة والتخطيط ومعالجة اللغة الطبيعية والإدراك ودعمَ الروبوتات.';
const sig=(x:number)=>1/(1+Math.exp(-x));
const t0=Date.now();
for(const [label,passage] of [['good',good],['bad',bad]] as const){
  const inputs=await tok(q,{text_pair:passage,padding:true,truncation:true,max_length:512});
  const o=(await model(inputs)) as any;
  console.log(label,'logit',o.logits.data[0].toFixed(3),'prob',sig(o.logits.data[0]).toFixed(4));
}
console.log('ms',Date.now()-t0);
