import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot():
    with open('results/paths_test.csv') as f:
        rows = [r for r in csv.DictReader(f) if r['B']=='30']
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True, sharey='row')
    colors = dict(FCFS='#bd642d', Fixed='#4765bb', Adaptive='#008578', Offline='#414756')
    for j, (case,title) in enumerate(zip(['uniform','rise','fall'],['Без сдвига','Рост','Снижение'])):
        axes[0,j].set_title(title)
        for i, (k,label) in enumerate(zip(['revenue','used','threshold'],
                                           ['Выручка','Принято заказов','Порог до решения'])):
            ax = axes[i,j]
            if j==0:
                ax.set_ylabel(label)
            ax.grid(alpha=.18)
            ax.axvline(50.5, color='gray', ls=':', lw=1)
            for name,color in colors.items():
                if i==2 and name in ('FCFS','Offline'):
                    continue
                y = [float(r[k] or 'nan') for r in rows if r['case']==case and r['method']==name]
                ax.plot(range(1,101), y, label=name, color=color, ls='--' if name=='Offline' else '-', lw=2)
            ax.set_xticks([1,25,50,75,100])
            if i==2:
                ax.set_xlabel('Номер заказа')
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig('results/paths_test.png', dpi=160)
    plt.close(fig)
