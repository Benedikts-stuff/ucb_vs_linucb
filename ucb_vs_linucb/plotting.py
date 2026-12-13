import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def init_style():
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (10, 6)


def plot_results(results_dict, title, ylabel, filename, xlabel=r"$t$", ylim=None):
    sns.set_theme(style="ticks")

    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
    })
    
    plt.figure(figsize=(10, 6))
    
    colors = sns.color_palette("colorblind", n_colors=len(results_dict))
    
    for (name, data), color in zip(results_dict.items(), colors):
        min_len = min([len(run) for run in data])
        truncated_data = np.array([run[:min_len] for run in data])
        
        mean = np.mean(truncated_data, axis=0)
        std = np.std(truncated_data, axis=0)
        
        plt.plot(mean, label=name, linewidth=2.5, color=color)
        
        plt.fill_between(range(min_len), mean - std, mean + std, alpha=0.15, color=color, linewidth=0)

    if ylim is not None:
        plt.ylim(*ylim)     

    plt.title(title, fontsize=19, pad=15)
    plt.xlabel(xlabel, fontsize=18, labelpad=10)
    plt.ylabel(ylabel, fontsize=18, labelpad=10)
    
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    
    sns.despine()
    
    plt.legend(loc='best', fontsize=15, frameon=False)
    
    plt.tight_layout()
    if filename:
        plt.savefig(
            filename, 
            bbox_inches='tight',
            transparent=True,
            dpi=300
        )
        print(f"saved as {filename}")
    plt.show()


def plot_combined_results(dict_left, dict_right, title_left, title_right, ylabel, filename, xlabel=r"$t$", ylim=None):
    sns.set_theme(style="ticks")
    
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
    })

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    colors = sns.color_palette("colorblind", n_colors=max(len(dict_left), len(dict_right)))
    
    def plot_on_ax(ax, results_dict, title, y_lim=None):
        for (name, data), color in zip(results_dict.items(), colors):
            min_len = min([len(run) for run in data])
            truncated_data = np.array([run[:min_len] for run in data])
            
            mean = np.mean(truncated_data, axis=0)
            std = np.std(truncated_data, axis=0)
            
            ax.plot(mean, label=name, linewidth=2.5, color=color)
            ax.fill_between(range(min_len), mean - std, mean + std, alpha=0.15, color=color, linewidth=0)
            
         
        ax.set_title(title, fontsize=19, pad=15)
        ax.set_xlabel(xlabel, fontsize=18, labelpad=10)
        ax.set_ylabel(ylabel, fontsize=18, labelpad=10)
        ax.tick_params(axis='both', labelsize=15)

        if y_lim:
            ax.set_ylim(y_lim)

        ax.grid(axis='y', linestyle='--', alpha=0.6)
        ax.legend(loc='best', fontsize=15, frameon=False)

    plot_on_ax(axes[0], dict_left, title_left, ylim)
    plot_on_ax(axes[1], dict_right, title_right, ylim)
    
    sns.despine(fig=fig)
    plt.tight_layout()
    if filename:
        plt.savefig(
            filename, 
            bbox_inches='tight',
            transparent=True,
            dpi=300
        )
        print(f"saved as {filename}")
    plt.show()


def plot_movie_baselines(df, filename=None):
    movie_stats = df.groupby('Arm')['Reward'].agg(['mean', 'count']).sort_values(by='mean', ascending=False)
    
    sns.set_theme(style="ticks")

    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
    })

    fig, ax = plt.subplots(figsize=(12, 5))
    
    primary_color = sns.color_palette("colorblind")[0]
    mean_color = sns.color_palette("colorblind")[3] 
    
    bars = ax.bar(range(len(movie_stats)), movie_stats['mean'], alpha=0.85, color=primary_color, linewidth=0)
    
    ax.set_xlabel(r'Movies sorted by global rating', fontsize=18, labelpad=10)
    ax.set_ylabel('Share with Rating $\ge 4$', fontsize=18, labelpad=10)
    
    ax.set_xticks(range(len(movie_stats)))
    ax.set_xticklabels([f"{i+1}" for i in range(len(movie_stats))], fontsize=12)
    ax.tick_params(axis='y', labelsize=12)
    ax.set_ylim(0, 1.05)
    
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.015, f'{yval:.2f}', 
                ha='center', va='bottom', fontsize=10)
        
    global_mean = df['Reward'].mean()
    ax.axhline(global_mean, color=mean_color, linestyle='--', linewidth=2, label=f'Global Mean ({global_mean:.2f})')
    
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    
    sns.despine()
    ax.legend(loc='upper right', fontsize=15, frameon=False)
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, bbox_inches='tight', transparent=True, dpi=300)
        print(f"Plot saved as {filename}")
        
    plt.show()


def plot_beta_t(beta_t, filename=None):
    sns.set_theme(style="ticks")
    plt.rcParams.update({
        "text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    })
    
    t_values = np.arange(1, len(beta_t) + 1)
    
    plt.figure(figsize=(8, 5))
    plt.plot(t_values, beta_t, color=sns.color_palette("colorblind")[0], linewidth=2.5)
    plt.title(r"Theoretical Confidence Parameter $\beta_t$", fontsize=16, pad=15)
    plt.xlabel(r"$t$", fontsize=15, labelpad=10)
    plt.ylabel(r"$\beta_t$", fontsize=15, labelpad=10)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    sns.despine()
    plt.tight_layout()
    if filename:
        plt.savefig(filename, bbox_inches='tight', transparent=True, dpi=300)
        print(f"saved as {filename}")
    plt.show()
