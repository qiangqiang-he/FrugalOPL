"""Plot a compact collection summary; no model, responses, or credentials needed."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--font',type=Path,help='Path to a Chinese font, such as Microsoft YaHei or Noto Sans CJK.')
    args=parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import dates as mdates, font_manager, pyplot as plt
    if args.font:
        font_manager.fontManager.addfont(str(args.font))
        family=font_manager.FontProperties(fname=str(args.font)).get_name()
    else:
        family=font_manager.FontProperties(fname=font_manager.findfont(
            font_manager.FontProperties(family=['Microsoft YaHei','Noto Sans CJK SC','WenQuanYi Zen Hei']),
            fallback_to_default=False)).get_name()
    plt.rcParams.update({'font.family':family,'font.size':11,'axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.titlepad':12})
    data=json.loads(args.summary.read_text(encoding='utf-8'))
    tz=timezone(timedelta(hours=8))
    dates=[datetime.fromtimestamp(p['unix'],tz) for p in data['points']]
    counts=[p['collected']/1000 for p in data['points']]
    blue,gray,orange='#2166ac','#858b94','#c16920'
    fig,(left,right)=plt.subplots(1,2,figsize=(12,4.4),gridspec_kw={'width_ratios':[1.15,1]})
    left.plot(dates,counts,color=blue,lw=2)
    left.fill_between(dates,counts,color=blue,alpha=.07)
    left.scatter(dates[-1],counts[-1],color=blue,s=28,zorder=3)
    target_questions=data.get('target_questions',data['total_questions'])
    target=target_questions/1000
    left.axhline(target,color=gray,ls='--',lw=1)
    finalized=data.get('finalized_questions')
    target_label=f"目标 {target_questions:,} 题"
    if finalized is not None:
        target_label=(f"原目标 {target_questions:,} 题（已提前结束）" if finalized<target_questions
                      else f"目标 {target_questions:,} 题（已完成）")
    left.text(dates[0],target+.65,target_label,color='#59616a',fontsize=10)
    change=datetime.fromtimestamp(data['temperature_change_unix'],tz)
    left.axvline(change,color=orange,ls=':',lw=1.3)
    left.text(change,target*.53,' 温度 1.5',color=orange,rotation=90,va='center',fontsize=10)
    left.set(title='累计已收集题数',ylabel='题数（千）',ylim=(0,32))
    left.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4,maxticks=6))
    left.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d\n%H:%M',tz=tz))
    left.tick_params(axis='x',labelsize=9)
    left.grid(axis='y',alpha=.18)
    rows=data['completed_rounds']
    numbers=[r['round'] for r in rows]
    heights=[r['new_per_1000_rollouts'] for r in rows]
    colors=[gray if r['temperature']==1.0 else blue for r in rows]
    right.bar(numbers,heights,color=colors,width=.7)
    right.set(title='剩余题目的收集命中率',xlabel='采样轮次',ylabel='每 1,000 条回复新增题数',ylim=(0,29))
    stride=max(1,(len(numbers)+13)//14)
    special_ticks={n for n in (14,numbers[-1] if numbers else None) if n in numbers}
    ticks=sorted(special_ticks | {n for n in numbers[::stride]
                                if all(abs(n-special)>=stride for special in special_ticks)})
    right.set_xticks(ticks,[str(n)+'*' if n==14 else str(n) for n in ticks],fontsize=9)
    right.grid(axis='y',alpha=.18)
    right.set_axisbelow(True)
    from matplotlib.patches import Patch
    right.legend(handles=[Patch(color=gray,label='温度 1.0'),Patch(color=blue,label='温度 1.5')],frameon=False,fontsize=9)
    as_of=datetime.fromtimestamp(data['as_of_unix'],tz).strftime('%m-%d %H:%M')
    headline=(f"最终保留 {finalized:,} 题 · 已结束" if finalized is not None
              else f"已收集 {data['collected_questions']:,} / 目标 {target_questions:,} 题")
    fig.suptitle(f"错误解答收集进度 · {as_of} · {headline}",fontsize=14,y=1.02)
    fig.tight_layout(w_pad=2.5)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=160,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    print(json.dumps(dict(output=str(args.output),as_of=as_of,collected=data['collected_questions'])))


if __name__=='__main__':
    main()
