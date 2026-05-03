'''
Модуль попередньої обробки тексту.
Виконує: очищення, нормалізацію, токенізацію,
         лематизацію, видалення стоп-слів.
'''

import re

NLP             = None
SPACY_AVAILABLE = False

try:
    import spacy
    NLP = spacy.load('en_core_web_sm')
    SPACY_AVAILABLE = True
except Exception:
    print('\n')


STOPWORDS_EN = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
    'for', 'of', 'with', 'by', 'from', 'up', 'as', 'is', 'was',
    'are', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
    'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may',
    'might', 'shall', 'can', 'this', 'that', 'these', 'those',
    'i', 'me', 'my', 'we', 'our', 'you', 'your', 'he', 'she',
    'it', 'its', 'they', 'their', 'them', 'his', 'her', 'not',
    'no', 'so', 'if', 'then', 'than', 'too', 'also', 'just',
    'about', 'into', 'over', 'after', 'very', 'more', 'most',
    'out', 'all', 'both', 'each', 'such', 'only', 'own', 'same',
    'while', 'during', 'before', 'between', 'through',
}


def clean_text(text: str) -> str:
    if not text or not isinstance(text, str):
        return ''
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'[^a-zA-Zа-яА-ЯіІїЇєЄ\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.lower().strip()


def _tokenize_spacy(text: str) -> list:
    doc = NLP(text)
    return [
        token.lemma_ for token in doc
        if not token.is_stop and token.is_alpha and len(token.text) > 2
    ]


def _tokenize_simple(text: str) -> list:
    return [
        t for t in text.split()
        if t not in STOPWORDS_EN and t.isalpha() and len(t) > 2
    ]


def preprocess_text(text: str) -> str:
    cleaned = clean_text(text)
    tokens  = _tokenize_spacy(cleaned) if SPACY_AVAILABLE else _tokenize_simple(cleaned)
    return ' '.join(tokens)


def preprocess_dataframe(df, text_column: str = 'title'):
    '''
    Застосування конвеєру обробки до стовпця DataFrame.
    Виводить колонку processed_text.
    '''
    # Автовизначення колонки якщо 'title' відсутня
    if text_column not in df.columns:
        for fallback in ['name', 'title', 'text']:
            if fallback in df.columns:
                text_column = fallback
                break

    print(f'\nОбробка "{text_column}" ({len(df)} записів):')
    df = df.copy()
    df['processed_text'] = df[text_column].apply(
        lambda x: preprocess_text(str(x))
    )
    for i, row in df.head(3).iterrows():
        print(f'  [{i}] "{str(row[text_column])[:50]}" → "{row["processed_text"][:50]}"')
    print(f'Готово. Оброблено {len(df)} записів.')
    return df