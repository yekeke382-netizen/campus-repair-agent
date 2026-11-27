import streamlit as st,joblib,json
from core import *
st.set_page_config(page_title='校园报修分流',layout='centered')
st.title('校园报修工单分流 Agent')
st.caption('本地模拟演示 · 不发送真实工单 · 不用于实际紧急判断')
try:
 model=joblib.load(ROOT/'artifacts/model.joblib'); threshold=json.loads((ROOT/'artifacts/threshold.json').read_text(encoding='utf-8'))['selected']
except Exception as e:
 st.error('模型加载失败，请先运行 python experiment.py：'+str(e)); st.stop()
example=st.selectbox('示例输入',['宿舍水龙头一直漏水','电灯冒烟了请检查','这边有点不对劲'])
text=st.text_area('报修描述',value=example)
if st.button('提交报修'): st.session_state.result=route(text,model,threshold)
def confirm_category():
 try:
  cat=st.session_state.confirm_category
  position=json.loads((ROOT/'config/positions.json').read_text(encoding='utf-8'))[cat]
  st.session_state.result.update(category=cat,position=position,status='人工已确认')
  st.session_state.pop('confirm_error',None)
 except Exception:
  st.session_state.confirm_error='岗位配置不可用，请联系值班人员登记'

if 'result' in st.session_state:
 r=st.session_state.result
 st.subheader('工单建议')
 if any('演示风险词' in x for x in r['reasons']): st.warning('优先人工处理：演示风险词触发')
 st.write('确认后的类别：' if r['status']=='人工已确认' else '预测类别：',r['category'] or '待确认')
 if r['status']=='人工已确认':
  st.write('分类方式：','人工确认')
 if r['confidence'] is None:
  skipped='风险词触发，已跳过模型预测' if any('演示风险词' in x for x in r['reasons']) else '前置规则触发，已跳过模型预测'
  st.write('模型置信度：','不适用（'+skipped+'）')
 else:
  st.write('模型置信度：',f"{r['confidence']:.3f}")
  st.caption('概率未经过校准；该数值为人工确认前的原模型预测置信度' if r['status']=='人工已确认' else '概率未经过校准')
 st.write('建议派单至：',r['position'] or '待人工确认')
 st.write('处理状态：',r['status'])
 st.write('原复核原因：' if r['status']=='人工已确认' else '复核原因：','；'.join(r['reasons']) or '无')
 if r['status']=='人工复核':
  st.selectbox('人工选择或修改类别',LABELS,key='confirm_category')
  st.button('确认类别',on_click=confirm_category)
 if 'confirm_error' in st.session_state: st.error(st.session_state.confirm_error)
