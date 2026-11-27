import json,csv,sys,platform,importlib.metadata as md
from pathlib import Path
import numpy as np,joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,f1_score
from core import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=[]
objects=[['水龙头漏水','马桶堵塞','水管破裂','洗手池排水慢','淋浴喷头出水少','冲水箱无法蓄水','地漏返污水','供水阀门关不紧','饮水机接头渗水','便池冲水失灵'],['电灯不亮','插座没电','灯管闪烁','照明忽明忽暗','电闸反复跳开','墙壁开关失灵','走廊灯罩脱落','日光灯发出异响','电源面板松动','台灯线路断开'],['门锁卡住','窗户关不上','桌子摇晃','椅子断腿','柜子合页脱落','床板断裂','抽屉拉不开','纱窗破损','门把手脱落','书架隔板松动'],['空调不制冷','风扇不转','排风机噪声大','通风设备停转','冷气机漏冷媒','送风口没有风','新风系统异响','温控器失灵','压缩机频繁停机','换气扇叶卡住']]
for c,items in enumerate(objects):
 for g,item in enumerate(items):
  split='train' if g<6 else 'val' if g<8 else 'test'
  for v,loc in enumerate(['宿舍','教室','自习室','活动室','值班室']): rows.append(dict(id=f'{c}-{g}-{v}',text=f'{loc}的{item}，请安排检查维修',label=LABELS[c],source='AI辅助构造的匿名模拟文本，非真实工单',group=f'{c}-{g}',split=split))
with open(ROOT/'data/samples.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
assert len({r['text'] for r in rows})==len(rows)
sets={s:[r for r in rows if r['split']==s] for s in ['train','val','test']}
m=Pipeline([('tfidf',TfidfVectorizer(analyzer='char',ngram_range=(1,3),sublinear_tf=True)),('lr',LogisticRegression(C=4,max_iter=1000,random_state=42))]);m.fit([r['text'] for r in sets['train']],[r['label'] for r in sets['train']]);joblib.dump(m,ROOT/'artifacts/model.joblib')
v=sets['val'];vp=m.predict_proba([r['text'] for r in v]); truth=np.array([r['label'] for r in v]);pred=m.classes_[vp.argmax(1)];conf=vp.max(1)
candidates=[]
for t in [.3,.4,.5,.6,.7,.8]:
 a=conf>=t; candidates.append(dict(threshold=t,coverage=float(a.mean()),error=float((pred[a]!=truth[a]).mean()) if a.any() else None))
valid=[r for r in candidates if r['error'] is not None and r['error']<=.1];selected=max(valid,key=lambda r:(r['coverage'],r['threshold']))['threshold'] if valid else .8
(ROOT/'artifacts/threshold.json').write_text(json.dumps(dict(selected=selected,candidates=candidates,criterion='验证集自动错误率<=10%时覆盖率最大，同覆盖取最高阈值；无可行候选取0.8'),ensure_ascii=False,indent=2),encoding='utf-8')
test=sets['test']; y=[r['label'] for r in test];summary={}; predictions=[]
for name,preds in [('baseline',[baseline(r['text']) for r in test]),('model',m.predict([r['text'] for r in test]).tolist())]:
 summary[name]=dict(accuracy=accuracy_score(y,preds),macro_f1=f1_score(y,preds,labels=LABELS,average='macro',zero_division=0),report=classification_report(y,preds,labels=LABELS,output_dict=True,zero_division=0))
 cm=confusion_matrix(y,preds,labels=LABELS+['无法分类']); np.savetxt(ROOT/f'results/{name}_confusion.csv',cm,delimiter=',',fmt='%d')
 fig,ax=plt.subplots();ax.imshow(cm,cmap='Blues');ax.set(xlabel='Predicted class (0-3; 4=abstain)',ylabel='True class',xticks=range(5),yticks=range(5));
 for i in range(5):
  for j in range(5): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
 fig.savefig(ROOT/f'results/{name}_confusion.png');plt.close(fig)
 for r,p in zip(test,preds): predictions.append(dict(**r,method=name,prediction=p))
for low in [True,False]:
 out=[route(r['text'],m,selected,low) for r in test];auto=[(r,o) for r,o in zip(test,out) if o['status']=='自动分流'];summary['agent' if low else 'no_threshold']=dict(total=len(test),automatic=len(auto),coverage=len(auto)/len(test),review_rate=1-len(auto)/len(test),automatic_error=sum(r['label']!=o['category'] for r,o in auto)/len(auto) if auto else None)
 for r,o in zip(test,out): predictions.append(dict(**r,method='agent' if low else 'no_threshold',**o))
boundary=[]
for text,expected,mp in [('', '人工复核',None),('abc123','人工复核',None),('明天天气如何','人工复核',None),('水龙头漏水而且电灯不亮','人工复核',None),('插座冒烟了','人工复核',None),('触电需要登记','人工复核',None),('宿舍水龙头一直漏水','自动分流',None),('东西坏了不太好用','人工复核',None),('宿舍水龙头一直漏水','人工复核',{})]:
 for low in [True,False]:
  o=route(text,m,selected,low,mp);boundary.append(dict(text=text,expected=expected,low=low,config='empty' if mp=={} else 'normal',**o))
(ROOT/'results/predictions.json').write_text(json.dumps(predictions,ensure_ascii=False,indent=2),encoding='utf-8');(ROOT/'results/boundary.json').write_text(json.dumps(boundary,ensure_ascii=False,indent=2),encoding='utf-8');summary['splits']={s:len(v) for s,v in sets.items()};summary['threshold']=selected
(ROOT/'results/metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
versions={n:md.version(n) for n in ['scikit-learn','streamlit','numpy','scipy','joblib','matplotlib','reportlab','pymupdf']};(ROOT/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions.items()),encoding='utf-8');(ROOT/'results/environment.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),versions=versions),indent=2))
print(json.dumps(summary,ensure_ascii=False,indent=2))
