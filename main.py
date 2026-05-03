'''
Предмет: Аналіз та обробка природної мови (NLP).
Лабораторна робота №6. Методи і технології глибинного навчання для NLP.
Виконав: Пакуляк Олександр
Варіант: 6

Головний файл програми. Забезпечує послідовний виклик
усіх модулів відповідно до трьох рівнів складності:
    Рівень І   - Web-скрапінг та агрегація оголошень.
    Рівень ІІ  - Порівняльний аналіз подібності (SBERT ембединги).
    Рівень ІІІ - Аналіз тональності відгуків (DistilBERT).
'''

import os
import pandas as pd
from scraper        import collect_all_cars, collect_reviews, save_to_csv
from preprocessing  import preprocess_dataframe
from similarity     import run_similarity_analysis
from sentiment      import run_sentiment_analysis


RESULTS_DIR = 'results'
PAGES = 5 # кількість сторінок скрапінгу з кожного сайту


def print_stage(number: int, title: str) -> None:
    print('\n' + '=' * 60)
    print(f'  Рівень {number}: {title}')
    print('=' * 60)


# Рівень І: Web-скрапінг та агрегація
def run_level_1() -> pd.DataFrame:
    '''
    Рівень І - Web-скрапінг автомобільних платформ та
    агрегація оголошень за категоріями.

    Платформи: auto.ria.com, rst.ua, vidi-automarket.com.ua
    Категорії: Позашляховик, Седан, Універсал
    '''
    print_stage(1, 'Web-скрапінг та агрегація оголошень')

    print('\nЗбір оголошень з автомобільних платформ:')
    df_cars = collect_all_cars(pages=PAGES)

    if df_cars.empty:
        print('  Не вдалося зібрати оголошення.')
        return df_cars

    save_to_csv(df_cars, 'output_cars_all.csv', RESULTS_DIR)

    print('\nЗбереження файлів по платформах:')
    for source in df_cars['source'].unique():
        safe = source.replace('.', '_').replace('-', '_')
        save_to_csv(df_cars[df_cars['source'] == source],
                    f'output_cars_{safe}.csv', RESULTS_DIR)

    print('\nЗбереження файлів по категоріях:')
    for category in df_cars['category'].unique():
        safe = category.replace(' ', '_')
        save_to_csv(df_cars[df_cars['category'] == category],
                    f'output_cars_{safe}.csv', RESULTS_DIR)

    print('\nСтатистика зібраних оголошень:')
    print(f'  Загальна кількість: {len(df_cars)}')
    print('\n  По платформах:')
    print(df_cars.groupby('source')['title'].count().to_string())
    print('\n  По категоріях:')
    print(df_cars.groupby('category')['title'].count().to_string())
    print('\n  По платформах та категоріях:')
    print(df_cars.groupby(['source', 'category']).size().unstack(fill_value=0).to_string())

    return df_cars


# Рівень ІІ: Порівняльний аналіз подібності (SBERT)
def run_level_2(df_cars: pd.DataFrame) -> pd.DataFrame:
    '''
    Рівень ІІ - Попередня обробка тексту та порівняльний
    аналіз подібності між платформами (нейромережева модель SBERT).

    Алгоритм:
        1. Очищення, нормалізація, токенізація, лематизація (preprocessing).
        2. Завантаження SBERT.
        3. Кодування текстів оголошень у семантичні ембединги.
        4. Косинусна подібність між платформами (центроїди ембедингів).
        5. Порівняльний аналіз по категоріях.
        6. Heatmap, bar chart, текстовий звіт.
    '''
    print_stage(2, 'Порівняльний аналіз подібності платформ (SBERT)')

    if df_cars.empty:
        print('  Немає даних для аналізу.')
        return df_cars

    print('\nПопередня обробка тексту оголошень:')
    df_processed = preprocess_dataframe(df_cars, text_column='title')
    save_to_csv(df_processed, 'output_cars_processed.csv', RESULTS_DIR)

    print('\nЗапуск порівняльного аналізу (SBERT ембединги):')
    run_similarity_analysis(df_processed)

    return df_processed


# Рівень ІІІ: Аналіз тональності відгуків (DistilBERT)
def run_level_3() -> pd.DataFrame:
    '''
    Рівень ІІІ - Збір відгуків та аналіз їх тональності
    нейромережевою моделлю DistilBERT.

    Алгоритм:
        1. Збір відгуків з auto.ria.com/uk/reviews/.
        2. Переклад відгуків (uk → en) через GoogleTranslator.
        3. DistilBERT → label + confidence score.
        4. Класифікація: Positive / Neutral / Negative.
        5. Графіки (bar, pie, heatmap). Збереження CSV.
    '''
    print_stage(3, 'Аналіз тональності відгуків про автомобілі (DistilBERT)')

    print('\nЗбір відгуків:')
    df_reviews = collect_reviews(pages=3)

    if df_reviews.empty:
        print('  Не вдалося зібрати відгуки.')
        return df_reviews

    save_to_csv(df_reviews, 'output_reviews.csv', RESULTS_DIR)

    print('\nЗапуск аналізу тональності (DistilBERT):')
    df_result = run_sentiment_analysis(df_reviews)

    print('\nПідсумкова статистика тональності:')
    print('\n  Загальний розподіл:')
    for label, cnt in df_result['final_label'].value_counts().items():
        print(f'  {label:<10}: {cnt:3d} ({cnt / len(df_result) * 100:5.1f}%)')

    print('\n  Розподіл по категоріях:')
    summary = df_result.groupby(['category', 'final_label']).size().unstack(fill_value=0)
    for col in ['Positive', 'Neutral', 'Negative']:
        if col not in summary.columns:
            summary[col] = 0
    print(summary[['Positive', 'Neutral', 'Negative']].to_string())

    if 'distilbert_score' in df_result.columns:
        print('\n  Середній confidence score по категоріях:')
        print(df_result.groupby('category')['distilbert_score'].mean().round(4).to_string())

    return df_result


# Фінальний звіт
def print_final_report() -> None:
    print('\n' + '=' * 60)
    print('  Фінальний звіт: збережені файли результатів')
    print('=' * 60)

    if not os.path.exists(RESULTS_DIR):
        return

    files = sorted(os.listdir(RESULTS_DIR))
    for ext, label in [('.csv', 'CSV-файли'), ('.png', 'Графіки PNG'), ('.txt', 'Текстові файли')]:
        group = [f for f in files if f.endswith(ext)]
        print(f'\n  {label} ({len(group)}):')
        for f in group:
            print(f'    {f}')


# Головна функція
def main() -> None:
    print('=' * 60)
    print('  Лабораторна робота №6')
    print('  Методи і технології глибинного навчання для NLP')
    print('  Платформи: auto.ria.com | rst.ua | vidi-automarket.com.ua')
    print('  Моделі: SBERT (Рівень ІІ) | DistilBERT (Рівень ІІІ)')
    print('=' * 60)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    df_cars = run_level_1()

    if not df_cars.empty:
        run_level_2(df_cars)

    run_level_3()

    print_final_report()

    print('=' * 60)
    print('  Програму успішно завершено!')
    print('=' * 60)


if __name__ == '__main__':
    main()