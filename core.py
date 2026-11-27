import json,re,joblib
from pathlib import Path
ROOT=Path(__file__).parent
LABELS=['水管与用水设施','电气与照明','门窗与家具','空调与通风']
KEYS=[['水龙头','水管','马桶','漏水','洗手池'],['电灯','插座','照明','断电','灯管'],['门锁','窗户','桌子','椅子','柜子'],['空调','风扇','排风','通风','制冷']]
def hits(text): return [i for i,ks in enumerate(KEYS) if any(k in text for k in ks)]
def baseline(text):
 h=hits(text); return LABELS[h[0]] if len(h)==1 else '无法分类'
def route(text,model,threshold,low=True,mapping=None):
 r=dict(category=None,confidence=None,position=None,status='人工复核',reasons=[])
 if any(k in text for k in ['冒烟','触电']): r['reasons'].append('演示风险词命中：'+','.join(k for k in ['冒烟','触电'] if k in text))
 if len(re.findall(r'[\u4e00-\u9fff]',text))<4: r['reasons'].append('空白或有效中文不足4字')
 if len(hits(text))>1: r['reasons'].append('命中多类设施，需拆分或确认')
 if any(k in text for k in ['成绩','请假','订餐','天气','失物']): r['reasons'].append('命中范围外主题')
 if r['reasons']: return r
 prob=model.predict_proba([text])[0]; j=prob.argmax(); r.update(category=str(model.classes_[j]),confidence=float(prob[j]))
 if low and prob[j]<threshold: r['reasons'].append('模型置信度低于验证集阈值')
 try:
  m=json.loads((ROOT/'config/positions.json').read_text(encoding='utf-8')) if mapping is None else mapping
  r['position']=m[r['category']]
 except Exception as e: r['reasons'].append('岗位配置不可用：'+type(e).__name__)
 if not r['reasons']: r['status']='自动分流'
 return r
