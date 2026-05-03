'''
Модуль аналізу тональності відгуків про автомобілі (Рівень ІІІ).
Модель: distilbert-base-uncased-finetuned-sst-2-english
Архітектура: DistilBERT Transformer -> Sequence Classification -> softmax
'''

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import pipeline

RESULTS_DIR = 'results'
THRESHOLD   = 0.60

print('Завантаження DistilBERT...')
classifier = pipeline(
    task='sentiment-analysis',
    model='distilbert-base-uncased-finetuned-sst-2-english',
    truncation=True,
    max_length=512
)
print('DistilBERT завантажено.')


# Переклад на англійську
def translate_to_english(text: str) -> str:
    if not text or len(text.strip()) < 3:
        return text
    try:
        from deep_translator import GoogleTranslator
        translated = GoogleTranslator(source='auto', target='en').translate(text)
        return translated if translated else text
    except Exception as e:
        print(f'  Помилка перекладу: {e}')
        return text


# Класифікація через локальний DistilBERT
def classify_distilbert(text: str) -> tuple:
    '''
    Класифікація тональності через локальний DistilBERT.
    POSITIVE + score >= 0.60 -> Positive
    NEGATIVE + score >= 0.60 -> Negative
    Інакше                   -> Neutral
    '''
    if not text or len(text.strip()) < 3:
        return 'Neutral', 0.5
    try:
        result    = classifier(text[:512])[0]
        raw_label = result['label']
        score     = result['score']

        if raw_label == 'POSITIVE' and score >= THRESHOLD:
            return 'Positive', round(score, 4)
        elif raw_label == 'NEGATIVE' and score >= THRESHOLD:
            return 'Negative', round(score, 4)
        else:
            return 'Neutral', round(score, 4)
    except Exception as e:
        print(f'  Помилка DistilBERT: {e}')
        return 'Neutral', 0.5


# Аналіз усього DataFrame
def analyze_sentiment_dataframe(df: pd.DataFrame,
                                 review_column: str = 'review') -> pd.DataFrame:
    '''
    Конвеєр для кожного відгуку:
    1. Переклад uk -> en (GoogleTranslator).
    2. DistilBERT -> label + confidence score.
    3. Класифікація: Positive / Neutral / Negative.
    '''
    print(f'\nАналіз тональності {len(df)} відгуків (DistilBERT).')
    print('Переклад uk -> en перед аналізом.\n')

    df = df.copy()
    translated_list, label_list, score_list = [], [], []

    for i, row in df.iterrows():
        original   = str(row[review_column])
        translated = translate_to_english(original)
        translated_list.append(translated)

        label, score = classify_distilbert(translated)
        label_list.append(label)
        score_list.append(score)

        car = str(row.get('car', ''))[:25]
        print(f'  [{i:02d}] {car:<25} DistilBERT: {label:<8} score={score:.4f}')

    df['translated']       = translated_list
    df['distilbert_label'] = label_list
    df['distilbert_score'] = score_list
    df['final_label']      = label_list

    print('\nРезультати:')
    for label, cnt in df['final_label'].value_counts().items():
        print(f'  {label:<10}: {cnt:3d} ({cnt / len(df) * 100:.1f}%)')
    return df


# Стовпчаста діаграма по категоріях
def plot_sentiment_by_category(df: pd.DataFrame,
                                filename: str = 'plot_sentiment_bar.png') -> None:
    pivot = df.groupby(['category', 'final_label']).size().unstack(fill_value=0)
    for col in ['Positive', 'Neutral', 'Negative']:
        if col not in pivot.columns:
            pivot[col] = 0
    pivot   = pivot[['Positive', 'Neutral', 'Negative']]
    fig, ax = plt.subplots(figsize=(9, 5))
    x, w    = np.arange(len(pivot.index)), 0.25
    colors  = {'Positive': '#4CAF50', 'Neutral': '#FF9800', 'Negative': '#F44336'}
    for i, (sent, color) in enumerate(colors.items()):
        bars = ax.bar(x + i * w, pivot[sent], w, label=sent,
                      color=color, alpha=0.85, edgecolor='white')
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.05,
                        str(int(h)), ha='center', va='bottom',
                        fontsize=10, fontweight='bold')
    ax.set_title('Розподіл тональності відгуків по категоріях\n(модель: DistilBERT)',
                 fontsize=12, pad=12)
    ax.set_xlabel('Категорія автомобіля', fontsize=11)
    ax.set_ylabel('Кількість відгуків', fontsize=11)
    ax.set_xticks(x + w)
    ax.set_xticklabels(pivot.index, fontsize=11)
    ax.legend(title='Тональність', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Збережено: {path}')


# Кругова діаграма
def plot_sentiment_pie(df: pd.DataFrame,
                       filename: str = 'plot_sentiment_pie.png') -> None:
    counts    = df['final_label'].value_counts()
    color_map = {'Positive': '#4CAF50', 'Neutral': '#FF9800', 'Negative': '#F44336'}
    colors    = [color_map.get(l, '#9E9E9E') for l in counts.index]
    fig, ax   = plt.subplots(figsize=(6, 6))
    _, _, autotexts = ax.pie(counts.values, labels=counts.index, colors=colors,
                              autopct='%1.1f%%', startangle=140, pctdistance=0.82,
                              wedgeprops={'edgecolor': 'white', 'linewidth': 2})
    for t in autotexts:
        t.set_fontsize(11)
        t.set_fontweight('bold')
    ax.set_title('Загальний розподіл тональності відгуків\n(модель: DistilBERT)',
                 fontsize=12, pad=16)
    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Збережено: {path}')


# Теплова карта confidence score
def plot_sentiment_heatmap(df: pd.DataFrame,
                            filename: str = 'plot_sentiment_heatmap.png') -> None:
    if not {'car', 'distilbert_score', 'final_label'}.issubset(df.columns):
        return

    def signed(row):
        s = row['distilbert_score']
        if row['final_label'] == 'Negative':
            return -s
        elif row['final_label'] == 'Neutral':
            return 0.0
        return s

    df_plot = df[['car', 'distilbert_score', 'final_label']].copy()
    df_plot['signed'] = df_plot.apply(signed, axis=1)
    df_plot = df_plot.set_index('car')[['signed']]
    df_plot.columns = ['Score']

    fig, ax = plt.subplots(figsize=(5, max(4, len(df_plot) * 0.45 + 1)))
    sns.heatmap(df_plot.astype(float), annot=True, fmt='.3f',
                cmap='RdYlGn', center=0, vmin=-1, vmax=1,
                linewidths=0.5, linecolor='white', ax=ax,
                cbar_kws={'label': 'Score (- Neg / + Pos)'})
    ax.set_title('Confidence Score (DistilBERT)\n(-1 = Neg, 0 = Neutral, +1 = Pos)',
                 fontsize=11, pad=12)
    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Збережено: {path}')


# Збереження CSV
def save_sentiment_results(df: pd.DataFrame,
                            filename: str = 'output_processed_reviews.csv') -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    cols = [c for c in ['car', 'category', 'review', 'translated',
                         'distilbert_label', 'distilbert_score',
                         'final_label'] if c in df.columns]
    df[cols].to_csv(path, index=False, encoding='utf-8-sig')
    print(f'Збережено: {path}')


# Головна функція
def run_sentiment_analysis(df_reviews: pd.DataFrame) -> pd.DataFrame:
    '''
    Головна функція аналізу тональності (Рівень ІІІ).
    Конвеєр: переклад -> DistilBERT -> класифікація -> графіки -> CSV.
    '''
    df_result = analyze_sentiment_dataframe(df_reviews, review_column='review')
    plot_sentiment_by_category(df_result)
    plot_sentiment_pie(df_result)
    plot_sentiment_heatmap(df_result)
    save_sentiment_results(df_result)
    print('\nАналіз тональності завершено (DistilBERT).')
    return df_result