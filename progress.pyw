from pathlib import Path
import csv, time
import tkinter as tk
from tkinter import ttk
folder=Path(__file__).resolve().parent/'results'/'panc8_source_train_6000'
root=tk.Tk()
root.title('scDAT  |  PANC8 训练进度')
root.configure(bg='white',padx=24,pady=18)
root.resizable(False,False)
def label(size,color,bold=False):
    l=tk.Label(root,bg='white',fg=color,font=('Microsoft YaHei UI',size,'bold' if bold else 'normal'),anchor='w',width=46)
    l.pack(fill='x',pady=3)
    return l
title=label(13,'#182639',True)
style=ttk.Style()
style.theme_use('clam')
style.configure('red.Horizontal.TProgressbar',background='#B73B47',troughcolor='#F2E8EA',borderwidth=0,thickness=14)
bar=ttk.Progressbar(root,maximum=6000,style='red.Horizontal.TProgressbar')
bar.pack(fill='x',pady=9)
stage=label(11,'#24364B')
score=label(10,'#57667A')
foot=label(9,'#697788')
def duration(seconds):
    m,s=divmod(int(max(0,seconds)),60)
    return f'{m:02d} 分 {s:02d} 秒'
def update():
    try:
        with (folder/'checkpoints.csv').open() as f:
            rows=list(csv.DictReader(f))
        last=rows[-1]
        best=max(rows,key=lambda r:(int(r['correct']),int(r['iteration'])))
        p=folder/'loss.csv'
        with p.open('rb') as f:
            f.seek(max(0,p.stat().st_size-1024))
            step=int(f.read().splitlines()[-1].split(b',')[0])
        age=time.time()-p.stat().st_mtime
        left=(float(last['elapsed_s'])-float(rows[0]['elapsed_s']))/max(1,int(last['iteration']))*(6000-step)-age
        bar['value']=step
        title.config(text=f'PANC8    {step:,} / 6,000    ·    {step/60:.1f}%')
        msg='预计训练剩余  '+duration(left) if left>0 else '等待下一次日志更新'
        if step==6000:
            msg='训练完成，正在导出预测与嵌入'
            for name,state in [('embedding.h5ad','正在计算嵌入指标'),('metrics.csv','正在生成 UMAP'),('umap.csv','正在绘制 UMAP'),('umap.png','训练完成，指标和 UMAP 已保存')]:
                file=folder/name
                if file.exists() and file.stat().st_size and time.time()-file.stat().st_mtime>2:
                    msg=state
        elif age>180:
            msg='超过 3 分钟没有新日志，请检查训练状态'
        stage.config(text=msg)
        score.config(text=f"最佳源域训练准确率  {float(best['source_accuracy']):.2%}     ·     迭代索引 {best['iteration']}")
        foot.config(text=time.strftime('%H:%M:%S')+'    每 100 次更新进度，关闭窗口不影响训练')
        if msg.endswith('已保存'): return
    except (OSError,ValueError,IndexError,KeyError,TypeError):
        stage.config(text='正在读取训练日志…')
    root.after(2000,update)
update()
root.attributes('-topmost',True)
root.after(2200,lambda:root.attributes('-topmost',False))
root.mainloop()

