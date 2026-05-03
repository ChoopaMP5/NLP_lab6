'''
Модуль веб-скрапінгу автомобільних платформ та відгуків.
Джерела оголошень: auto.ria.com, rst.ua, vidi-automarket.com.ua
Джерело відгуків:  auto.ria.com/uk/reviews/

Категорії:
  Седан
  Позашляховик
  Універсал
'''

import time
import requests
import pandas as pd
from bs4 import BeautifulSoup
import os


# HTTP-заголовок для імітації браузерного запиту
HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
        'AppleWebKit/537.36 (KHTML, like Gecko) '
        'Chrome/143.0.0.0 Safari/537.36'
    ),
    'Accept-Language': 'uk-UA,uk;q=0.9,en;q=0.8',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
}

RESULTS_DIR = 'results'
CATEGORIES  = ['Седан', 'Позашляховик', 'Універсал']


# URL-конфігурація по категоріях для кожної платформи
# auto.ria.com
AUTORIA_URLS = {
    'Седан': (
        'https://auto.ria.com/uk/search/?search_type=2&category=1'
        '&bodystyle[0]=3&abroad=0&customs_cleared=1&page={page}&limit=20'
    ),
    'Позашляховик': (
        'https://auto.ria.com/uk/search/?search_type=2&category=1'
        '&bodystyle[0]=5&abroad=0&customs_cleared=1&page={page}&limit=20'
    ),
    'Універсал': (
        'https://auto.ria.com/uk/search/?search_type=2&category=1'
        '&bodystyle[0]=2&abroad=0&customs_cleared=1&page={page}&limit=20'
    ),
}

# rst.ua
RST_URLS = {
    'Седан': (
        'https://rst.ua/ukr/oldcars/?region[]=0&body[]=10'
        '&make[]=0&year[]=0&year[]=0&price[]=0&price[]=0'
        '&x=0&fuel=0&e=0&gear=0&er=0&d=0&s=0&z=0&sort=0&k=0&start={page}'
    ),
    'Позашляховик': (
        'https://rst.ua/ukr/oldcars/?region[]=0&body[]=4'
        '&make[]=0&year[]=0&year[]=0&price[]=0&price[]=0'
        '&x=0&fuel=0&e=0&gear=0&er=0&d=0&s=0&z=0&sort=0&k=0&start={page}'
    ),
    'Універсал': (
        'https://rst.ua/ukr/oldcars/?region[]=0&body[]=5'
        '&make[]=0&year[]=0&year[]=0&price[]=0&price[]=0'
        '&x=0&fuel=0&e=0&gear=0&er=0&d=0&s=0&z=0&sort=0&k=0&start={page}'
    ),
}

# vidi-automarket.com.ua
VIDI_API_URLS = {
    'Седан': (
        'https://vidi-automarket.com.ua/ua/init-filters/'
        '?characteristic[body][sedan]=true'
        '&state=used&type=car&hasNDS=&sale=&minPrice=&maxPrice='
        '&minYear=&maxYear=&minMileage=&maxMileage='
        '&sortOrder=year-DESC&page={page}&isSelect='
    ),
    'Позашляховик': (
        'https://vidi-automarket.com.ua/ua/init-filters/'
        '?characteristic[body][vnedorozhnik]=true'
        '&state=used&type=car&hasNDS=&sale=&minPrice=&maxPrice='
        '&minYear=&maxYear=&minMileage=&maxMileage='
        '&sortOrder=year-DESC&page={page}&isSelect='
    ),
    'Універсал': (
        'https://vidi-automarket.com.ua/ua/init-filters/'
        '?characteristic[body][universal]=true'
        '&state=used&type=car&hasNDS=&sale=&minPrice=&maxPrice='
        '&minYear=&maxYear=&minMileage=&maxMileage='
        '&sortOrder=year-DESC&page={page}&isSelect='
    ),
}


# Допоміжна функція HTTP-запиту
def fetch_page(url: str, timeout: int = 15):
    '''
    Виконує HTTP GET-запит із затримкою для уникнення блокування.
    '''
    time.sleep(1.2)
    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout)
        response.raise_for_status()
        return BeautifulSoup(response.text, 'lxml')
    except requests.RequestException as e:
        print(f'   Помилка: {url[:80]} → {e}')
        return None


# Скрапер 1: auto.ria.com
def scrape_autoria_category(category: str, pages: int = 2) -> list:
    '''
    Збір оголошень з auto.ria.com для однієї категорії.
    '''
    results  = []
    url_tmpl = AUTORIA_URLS[category]
    seen     = set()

    for page in range(pages):
        url  = url_tmpl.format(page=page)
        soup = fetch_page(url)
        if not soup:
            continue

        cards = soup.find_all(
            'a', class_=lambda c: c and 'product-card' in c
        )
        print(f'  [auto.ria | {category}] стор.{page}: {len(cards)} карток')

        for card in cards:
            try:
                # Назва
                title_tag = card.find(
                    'div',
                    class_=lambda c: c and 'titleS' in c and 'fw-bold' in c
                )
                if not title_tag:
                    continue
                title = title_tag.get_text(strip=True)
                if not title or title in seen:
                    continue
                seen.add(title)

                # Опис
                desc_tag = card.find(
                    'div', class_=lambda c: c and 'ellipsis-1' in c
                )
                desc = desc_tag.get_text(strip=True) if desc_tag else ''

                results.append({
                    'title':    title,
                    'desc':     desc,
                    'category': category,
                    'source':   'auto.ria.com',
                })
            except Exception:
                continue

    return results


def scrape_autoria(pages: int = 2) -> list:
    '''
    Збір оголошень з auto.ria.com по всіх категоріях.
    '''
    print(f'\n[auto.ria.com] Скрапінг ({pages} сторінок/категорію):')
    results = []
    for cat in CATEGORIES:
        r = scrape_autoria_category(cat, pages)
        results.extend(r)
        print(f'  → {cat}: {len(r)} оголошень')
    print(f'[auto.ria.com] Всього: {len(results)}')
    return results


# Скрапер 2: rst.ua
def scrape_rst_category(category: str, pages: int = 2) -> list:
    '''
    Збір оголошень з rst.ua для однієї категорії.
    '''
    results  = []
    url_tmpl = RST_URLS[category]
    seen     = set()

    for page in range(1, pages + 1):
        url  = url_tmpl.format(page=page)
        soup = fetch_page(url)
        if not soup:
            continue

        cards = soup.find_all(
            'article', class_=lambda c: c and 'car-i' in c
        )
        print(f'  [rst.ua | {category}] стор.{page}: {len(cards)} карток')

        for card in cards:
            try:
                # Назва
                t_div     = card.find('div', class_='t')
                title_tag = t_div.find('a', class_='ai') if t_div else None
                if not title_tag:
                    continue
                title = title_tag.get_text(strip=True)
                if not title or title in seen:
                    continue
                seen.add(title)

                # Ціна
                pr_div    = card.find('div', class_='pr')
                price_tag = pr_div.find('b') if pr_div else None
                price     = price_tag.get_text(strip=True) if price_tag else ''

                results.append({
                    'title':    title,
                    'desc':     price,
                    'category': category,
                    'source':   'rst.ua',
                })
            except Exception:
                continue

    return results


def scrape_rst(pages: int = 2) -> list:
    '''
    Збір оголошень з rst.ua по всіх категоріях.
    '''
    print(f'\n[rst.ua] Скрапінг ({pages} сторінок/категорію):')
    results = []
    for cat in CATEGORIES:
        r = scrape_rst_category(cat, pages)
        results.extend(r)
        print(f'  → {cat}: {len(r)} оголошень')
    print(f'[rst.ua] Всього: {len(results)}')
    return results


# Скрапер 3: vidi-automarket.com.ua
def fetch_json(url: str, timeout: int = 15):
    '''
    Виконує HTTP GET-запит та повертає JSON.
    Використовується для API-ендпоінтів vidi-automarket.com.ua.
    '''
    time.sleep(1.0)
    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f'   JSON помилка: {url[:80]} → {e}')
        return None


def scrape_vidi_category(category: str, pages: int = 2) -> list:
    '''
    Збір оголошень з vidi-automarket.com.ua через JSON API.
    '''
    results  = []
    url_tmpl = VIDI_API_URLS[category]
    seen     = set()

    for page in range(1, pages + 1):
        url  = url_tmpl.format(page=page)
        data = fetch_json(url)

        if not data:
            continue

        # Дані авто знаходяться у полі vehicle[]
        vehicles = data.get('vehicle', [])
        print(f'  [vidi | {category}] стор.{page}: {len(vehicles)} карток')

        for v in vehicles:
            try:
                full_name = v.get('fullName', '').strip()
                year      = str(v.get('year', '')).strip()
                price     = str(v.get('price_dollar', '')).strip()

                if not full_name:
                    continue

                title = f'{full_name} {year}'.strip()

                if title in seen:
                    continue
                seen.add(title)

                results.append({
                    'title':    title,
                    'desc':     f'${price}' if price else '',
                    'category': category,
                    'source':   'vidi-automarket.com.ua',
                })
            except Exception:
                continue

        if not vehicles:
            break
        if not data.get('pagination', {}).get('nextPage', False) and page > 1:
            break

    return results


def scrape_vidi(pages: int = 2) -> list:
    '''
    Збір оголошень з vidi-automarket.com.ua по всіх категоріях.
    '''
    print(f'\n[vidi-automarket.com.ua] Скрапінг ({pages} сторінок/категорію):')
    results = []
    for cat in CATEGORIES:
        r = scrape_vidi_category(cat, pages)
        results.extend(r)
        print(f'  → {cat}: {len(r)} оголошень')
    print(f'[vidi-automarket.com.ua] Всього: {len(results)}')
    return results


# Скрапер відгуків: auto.ria.com/uk/reviews/
def scrape_autoria_reviews(pages: int = 3) -> list:
    '''
    Збір відгуків з auto.ria.com/uk/reviews/.
    '''
    results = []

    # Ключові слова для визначення категорії відгуку за назвою авто.
    cat_keywords = {
        'Позашляховик': [
            'land cruiser', 'land rover', 'pajero', 'pathfinder',
            'explorer', 'highlander', 'touareg', 'cayenne', 'prado',
            'x5', 'x6', 'gle', 'gls', 'q7', 'q8', 'lexus lx', 'lexus gx',
            'позашляховик', 'defender', 'discovery', 'santa fe', 'sorento',
            'rogue', 'cx-9', 'cx9', 'acura mdx', 'acura rdx',
            'infiniti qx', 'jeep', 'dodge journey', 'nissan x-trail',
            'qashqai', 'tiguan', 'sportage', 'kia niro', 'subaru xv',
            'renault koleos', 'nissan rogue', 'ford explorer',
            'toyota rav4', 'honda cr-v', 'honda hr-v',
            'mitsubishi outlander', 'mazda cx',
        ],
        'Універсал': [
            'outback', 'passat variant', 'a4 avant', 'a6 avant',
            'c5 aircross', '508 sw', 'universal', 'touring', 'комбі',
            'універсал', 'renault kangoo', 'berlingo', 'peugeot 5008',
            'opel insignia', 'skoda octavia combi', 'mondeo',
        ],
        'Седан': [
            'camry', 'corolla', 'civic', 'accord', 'focus', 'golf',
            'passat', 'octavia', 'a4', 'a6', 'mazda 3', 'mazda 6',
            'clio', 'polo', 'elantra', 'sonata', 'lancer', 'седан',
            'smart fortwo', 'aveo', 'accent', 'primera', 'fabia',
            'jetta', 'skoda fabia', 'seat leon', 'peugeot 308',
            'audi a4', 'audi a6', 'ford focus', 'opel astra',
            'bmw 3', 'bmw 5', 'mercedes-benz c', 'mercedes-benz e',
            'mercedes-benz a', 'chrysler', 'tesla', 'chevrolet bolt',
            'fiat', 'citroen c3', 'renault captur', 'toyota yaris',
            'volkswagen beetle', 'volkswagen golf', 'suzuki sx4',
            'subaru xv', 'kia magentis', 'infiniti qx70',
            'mitsubishi galant', 'chery', 'зaз', 'москвич',
        ],
    }

    def detect_category(car_name: str) -> str:
        name_lower = car_name.lower()
        # Перевірка по пріоритету: Позашляховик → Універсал → Седан
        for cat in ['Позашляховик', 'Універсал', 'Седан']:
            if any(kw in name_lower for kw in cat_keywords[cat]):
                return cat
        return 'Седан'  # за замовчуванням

    print(f'\n[auto.ria reviews] Скрапінг відгуків ({pages} сторінок):')

    for page in range(1, pages + 1):
        url  = f'https://auto.ria.com/uk/reviews/?page={page}'
        soup = fetch_page(url)
        if not soup:
            continue

        articles = soup.find_all('article', attrs={'data-review': True})

        if not articles:
            articles = soup.find_all(
                'article',
                class_=lambda c: c and 'reviews-car-card-i' in c
            )

        print(f'  стор.{page}: знайдено {len(articles)} відгуків')

        for article in articles:
            try:
                # Назва авто
                car_tag = None

                for a in article.find_all('a', href=True):
                    classes = [cls.strip() for cls in (a.get('class') or [])]
                    if any('reviews-cars_name-link' in cls for cls in classes):
                        car_tag = a
                        break

                if not car_tag:
                    h3 = article.find('h3')
                    if h3:
                        car_tag = h3.find('a')

                if not car_tag:
                    for a in article.find_all('a', href=True):
                        if '/reviews/' in a.get('href', ''):
                            car_tag = a
                            break

                car_name = car_tag.get_text(strip=True) if car_tag else ''
                if not car_name or len(car_name) < 3:
                    continue

                # Текст відгуку
                text_tag = None

                for p in article.find_all('p'):
                    itemprop = p.get('itemprop', '').strip()
                    if 'reviewBody' in itemprop:
                        text_tag = p
                        break

                if not text_tag:
                    for p in article.find_all('p'):
                        classes = [cls.strip() for cls in (p.get('class') or [])]
                        if any('reviews-car-card-desc-i' in cls for cls in classes):
                            text_tag = p
                            break

                if not text_tag:
                    for div in article.find_all('div'):
                        classes = [cls.strip() for cls in (div.get('class') or [])]
                        if any('reviews-cars_desc' in cls for cls in classes):
                            text_tag = div.find('p')
                            break

                review_text = text_tag.get_text(separator=' ', strip=True) if text_tag else ''
                if not review_text or len(review_text) < 10:
                    continue

                category = detect_category(car_name)

                results.append({
                    'car':      car_name,
                    'review':   review_text,
                    'category': category,
                })

            except Exception:
                continue

    print(f'[auto.ria reviews] Зібрано: {len(results)} відгуків')
    return results


# Головні функції
def collect_all_cars(pages: int = 2) -> pd.DataFrame:
    '''
    Запускає скрапінг усіх трьох платформ.
    '''
    all_data = []
    all_data.extend(scrape_autoria(pages))
    all_data.extend(scrape_rst(pages))
    all_data.extend(scrape_vidi(pages))

    df = pd.DataFrame(all_data) if all_data else pd.DataFrame()

    if df.empty:
        print('\nЖоден сайт не повернув даних.')
    else:
        print(f'\nЗагалом - {len(df)} оголошень.')
        pivot = df.groupby(['source', 'category']).size().unstack(fill_value=0)
        print(pivot.to_string())

    return df


def collect_reviews(pages: int = 3) -> pd.DataFrame:
    '''
    Збір відгуків з auto.ria.com для аналізу тональності.
    '''
    reviews = scrape_autoria_reviews(pages)
    df      = pd.DataFrame(reviews) if reviews else pd.DataFrame()
    if df.empty:
        print('Відгуки не вдалось зібрати.')
    return df


def save_to_csv(df: pd.DataFrame, filename: str,
                results_dir: str = 'results') -> None:
    '''
    Збереження DataFrame у CSV-файл.
    '''
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, filename)
    df.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'Збережено: {path}')