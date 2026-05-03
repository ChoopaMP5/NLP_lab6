'''
Модуль порівняльного аналізу подібності текстів (Рівень ІІ).
Модель: sentence-transformers/all-MiniLM-L6-v2
Архітектура: Transformer (BERT) -> Mean Pooling -> L2-нормалізація -> вектор 384-dim
'''

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

CATEGORIES  = ['Позашляховик', 'Седан', 'Універсал']
RESULTS_DIR = 'results'

print('Завантаження SBERT (all-MiniLM-L6-v2)...')
sbert_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
print('SBERT завантажено.')


# Кодування текстів через SBERT
def encode_texts(texts: list) -> np.ndarray:
    texts = [t if t and t.strip() else 'empty' for t in texts]
    return sbert_model.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )


# Покриття категорій по платформах
def analyze_category_coverage(df: pd.DataFrame) -> pd.DataFrame:
    coverage = df.groupby(['source', 'category']).size().unstack(fill_value=0)
    for cat in CATEGORIES:
        if cat not in coverage.columns:
            coverage[cat] = 0
    coverage = coverage.reindex(columns=CATEGORIES, fill_value=0)
    print('\nПокриття категорій по платформах:')
    print(coverage.to_string())
    return coverage


# Матриця подібності між платформами
def build_source_similarity_matrix(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Матриця косинусної подібності між платформами (SBERT ембединги).
    Для кожної платформи: тексти -> ембединги -> центроїд -> попарна cos_sim.
    '''
    print('\nМатриця подібності між платформами (SBERT):')

    sources      = df['source'].unique().tolist()
    source_texts = {
        s: [t for t in df[df['source'] == s]['processed_text'].tolist()
            if t and t.strip()]
        for s in sources
    }
    source_texts = {s: v for s, v in source_texts.items() if v}

    if len(source_texts) < 2:
        print('  Недостатньо джерел.')
        return pd.DataFrame()

    sources_list = list(source_texts.keys())
    centroids    = []

    for source in sources_list:
        print(f'  Ембединги: {source} ({len(source_texts[source])} текстів)')
        embs = encode_texts(source_texts[source])
        centroids.append(np.mean(embs, axis=0, keepdims=True))

    sim_matrix = cosine_similarity(np.vstack(centroids))
    df_sim     = pd.DataFrame(sim_matrix, index=sources_list, columns=sources_list).round(4)

    print('\nМатриця подібності:')
    print(df_sim.to_string())
    return df_sim


# Порівняльний аналіз по категоріях
def compare_platforms(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Попарний SBERT аналіз подібності між платформами для кожної категорії авто.
    '''
    print('\nПорівняльний аналіз по категоріях (SBERT):')

    sources = df['source'].unique().tolist()
    results = {}

    for category in CATEGORIES:
        df_cat         = df[df['category'] == category]
        sources_in_cat = [s for s in sources if s in df_cat['source'].values]
        if len(sources_in_cat) < 2:
            print(f'  [{category}] Недостатньо платформ.')
            continue

        platform_data = {}
        for source in sources_in_cat:
            texts = [t for t in df_cat[df_cat['source'] == source]['processed_text'].tolist()
                     if t and t.strip()]
            if texts:
                platform_data[source] = texts

        pair_scores    = []
        platform_names = list(platform_data.keys())

        for i in range(len(platform_names)):
            for j in range(i + 1, len(platform_names)):
                src_a = platform_names[i]
                src_b = platform_names[j]
                emb_a = encode_texts(platform_data[src_a])
                emb_b = encode_texts(platform_data[src_b])
                score = float(np.mean(cosine_similarity(emb_a, emb_b)))
                label = f'{src_a.split(".")[0]} <-> {src_b.split(".")[0]}'
                pair_scores.append((label, round(score, 4)))
                print(f'  [{category}] {src_a} <-> {src_b}: {score:.4f}')

        if pair_scores:
            avg               = float(np.mean([s for _, s in pair_scores]))
            results[category] = {p: s for p, s in pair_scores}
            results[category]['Середня'] = round(avg, 4)

    df_results            = pd.DataFrame(results).T
    df_results.index.name = 'Категорія'
    print('\nРезультати порівняння:')
    print(df_results.to_string())
    return df_results


# Теплова карта подібності
def plot_source_heatmap(df_sim: pd.DataFrame,
                         filename: str = 'plot_similarity_heatmap.png') -> None:
    if df_sim.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(df_sim, annot=True, fmt='.4f',
                cmap='YlOrRd', vmin=0, vmax=1,
                linewidths=0.5, linecolor='white', ax=ax,
                cbar_kws={'label': 'Косинусна подібність (SBERT)'})
    ax.set_title('Семантична подібність між платформами\n(all-MiniLM-L6-v2)',
                 fontsize=12, pad=14)
    ax.set_xlabel('Платформа', fontsize=10)
    ax.set_ylabel('Платформа', fontsize=10)
    ax.tick_params(axis='x', rotation=20)
    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Збережено: {path}')


# Бар-чарт покриття категорій
def plot_category_coverage(coverage: pd.DataFrame,
                            filename: str = 'plot_category_coverage.png') -> None:
    if coverage.empty:
        return
    fig, ax  = plt.subplots(figsize=(9, 5))
    x, width = np.arange(len(coverage.index)), 0.25
    colors   = ['#2196F3', '#FF9800', '#4CAF50']
    for i, cat in enumerate(CATEGORIES):
        if cat not in coverage.columns:
            continue
        bars = ax.bar(x + i * width, coverage[cat], width,
                      label=cat, color=colors[i], alpha=0.85, edgecolor='white')
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.1,
                        str(int(h)), ha='center', va='bottom', fontsize=10)
    ax.set_title('Покриття категорій автомобілів по платформах', fontsize=13, pad=12)
    ax.set_xlabel('Платформа', fontsize=11)
    ax.set_ylabel('Кількість оголошень', fontsize=11)
    ax.set_xticks(x + width)
    ax.set_xticklabels(coverage.index, rotation=10, fontsize=10)
    ax.legend(title='Категорія', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Збережено: {path}')


# Текстовий звіт
def save_similarity_report(df_sim, coverage, df_compare,
                            filename: str = 'output_similarity_report.txt') -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('=' * 60 + '\n')
        f.write('Звіт: Порівняльний Аналіз Автомобільних Платформ\n')
        f.write('Лабораторна робота №6. Методи і технології глибинного навчання для NLP.\n')
        f.write('Метод: SBERT (sentence-transformers/all-MiniLM-L6-v2)\n')
        f.write('=' * 60 + '\n\n')
        f.write('1. Покриття категорій по платформах\n' + '-' * 40 + '\n')
        f.write(coverage.to_string() + '\n\n')
        f.write('2. Матриця подібності (SBERT)\n' + '-' * 40 + '\n')
        if not df_sim.empty:
            f.write(df_sim.to_string() + '\n\n')
        f.write('3. Порівняльний аналіз по категоріях\n' + '-' * 40 + '\n')
        if not df_compare.empty:
            f.write(df_compare.to_string() + '\n\n')
        f.write('4. Висновки\n' + '-' * 40 + '\n')
        if not df_sim.empty:
            vals    = [df_sim.iloc[i, j] for i in range(len(df_sim))
                       for j in range(i + 1, len(df_sim.columns))]
            avg     = float(np.mean(vals)) if vals else 0.0
            verdict = 'Висока' if avg > 0.7 else ('Середня' if avg > 0.4 else 'Низька')
            f.write('Метод аналізу: SBERT (sentence-transformers/all-MiniLM-L6-v2)\n')
            f.write(f'Розмірність ембедингу: 384 виміри.\n')
            f.write(f'Середня подібність між платформами: {avg:.4f}\n')
            f.write(f'Висновок: {verdict} семантична подібність пропозицій.\n\n')
        if not coverage.empty:
            for source in coverage.index:
                row = coverage.loc[source]
                f.write(f'{source}: {int((row > 0).sum())}/{len(CATEGORIES)} '
                        f'категорій, {int(row.sum())} оголошень.\n')
    print(f'Збережено: {path}')


# Головна функція
def run_similarity_analysis(df: pd.DataFrame) -> None:
    '''
    Головна функція порівняльного аналізу (Рівень ІІ).
    Конвеєр: покриття -> SBERT ембединги -> матриця -> порівняння -> графіки -> звіт.
    '''
    coverage   = analyze_category_coverage(df)
    df_sim     = build_source_similarity_matrix(df)
    df_compare = compare_platforms(df)
    plot_source_heatmap(df_sim)
    plot_category_coverage(coverage)
    save_similarity_report(df_sim, coverage, df_compare)
    print('\nАналіз подібності завершено (SBERT).')