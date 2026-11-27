# 校园报修工单分流 Agent
本地Python、Streamlit与scikit-learn原型，无需API Key，不发送真实工单。

## 安装与运行
```bash
python -m pip install -r requirements.txt
python experiment.py
python -m streamlit run app.py
```
打开http://localhost:8501。GitHub存放代码与演示材料，不代表已部署在线网页。

## 演示
输入“宿舍水龙头一直漏水”并提交，正常分流到水暖维修组。输入“电灯冒烟了请检查”进入人工复核，选择电气与照明并确认，结果更新为电气维修组。

![正常分流](demo/dispatch_normal.png)
![人工确认](demo/dispatch_confirmed.png)
![暖通维修](demo/hvac_confirmed.png)

## 数据与实验
200条AI辅助构造模拟样例，非学校工单或调查。按设施情景组隔离地点改写，训练120、验证40、测试40。主模型字符TF-IDF(1,3)+LogisticRegression(C=4,random_state=42)，仅训练集拟合；阈值候选及选择记录在artifacts/threshold.json。准确率0.75、Macro-F1约0.7333。基线无命中或冲突记无法分类，测试不丢弃拒答；全部样例参与准确率分母。完整Agent自动分流10/40，自动错误0/10，复核30/40；关闭阈值后自动40/40，自动错误10/40。

## 配置
config/positions.json为自行编写的本地演示岗位映射，键为类别、值为建议维修组。缺键或读取失败转人工复核。人工复核不是第五个模型类别；风险词优先转人工，未运行模型时不显示概率。当前不主动追问，未校准概率不保证正确率。仅加载本项目可信模型。

## 学术与许可
生成式AI参与模拟数据、代码和草稿，学生须亲自核读与复现。scikit-learn为BSD-3-Clause，Streamlit为Apache-2.0；许可原文及依赖版本见THIRD_PARTY。其他项目代码未另行授予开源许可。实验只说明模拟数据上的表现。
