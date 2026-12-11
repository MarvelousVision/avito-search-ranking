import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def add_group_features(df):
    df = df.copy() 

    groups = df.groupby('search_id', sort=False)
    # Признак: размер выдачи (сколько всего товаров показано по этому запросу)
    df['group_size'] = (
        groups['search_id'].transform('size')
    )

    # Процентный ранг PCTR внутри выдачи 
    df['pctr_rank_pct'] = (
        groups['pctr'].rank(pct=True, method='average')
    )

    # Статистики PCTR по группе (среднее, медиана, макс, мин, стандартное отклонение)
    for stat in ['mean', 'median', 'max', 'min', 'std']:
        df[f'pctr_group_{stat}'] = (
            groups['pctr'].transform(stat)
        )

    # Насколько PCTR товара отличается от среднего PCTR в выдаче
    df['pctr_minus_mean'] = (
        df['pctr'] - df['pctr_group_mean']
    )

    # Насколько PCTR товара отличается от максимального PCTR в выдаче
    df['pctr_minus_max'] = (
        df['pctr'] - df['pctr_group_max']
    )

    # Процентный ранг цены внутри выдачи
    df['price_rank_pct'] = (
        groups['price'].rank(pct=True, method='average')
    )

    # Статистики цены по группе (медиана, мин, макс, стандартное отклонение)
    for stat in ['median', 'min', 'max', 'std']:
        df[f'price_group_{stat}'] = (
            groups['price'].transform(stat)
        )

    # Относительная цена 
    df['relative_log_price'] = (
        np.log1p(df['price'])
        - np.log1p(df['price_group_median'])
    )

    # Бинарный признак: цена равна нулю 
    df['price_is_zero'] = (
        df['price'].eq(0).astype('int8')
    )

    # Процентный ранг возраста товара внутри выдачи
    df['age_rank_pct'] = (
        groups['item_age_days']
        .rank(pct=True, method='average')
    )

    # Статистики возраста по группе (медиана, мин, макс, стандартное отклонение)
    for stat in ['median', 'min', 'max', 'std']:
        df[f'age_group_{stat}'] = (
            groups['item_age_days'].transform(stat)
        )

    # Насколько возраст товара отличается от медианного возраста в выдаче
    df['age_minus_median'] = (
        df['item_age_days'] - df['age_group_median']
    )

    return df
import re
from functools import lru_cache


@lru_cache(maxsize=50_000)
def normalize_text(text):
    return ' '.join(
        text.lower().replace('ё', 'е').split()
    )


@lru_cache(maxsize=50_000)
def tokenize(text):
    return frozenset(re.findall(r'\w+', text))


@lru_cache(maxsize=50_000)
def extract_numbers(text):
    return frozenset(re.findall(r'\d+', text))
def calculate_text_features(query, title):

    query = normalize_text(query)
    title = normalize_text(title)

    query_tokens = tokenize(query)
    title_tokens = tokenize(title)

    intersection = query_tokens & title_tokens
    union = query_tokens | title_tokens

    common_count = len(intersection)

    query_coverage = (
        common_count / len(query_tokens)
        if query_tokens else 0.0
    )

    title_coverage = (
        common_count / len(title_tokens)
        if title_tokens else 0.0
    )

    jaccard = (
        common_count / len(union)
        if union else 0.0
    )

    query_numbers = extract_numbers(query)
    title_numbers = extract_numbers(title)

    number_coverage = (
        len(query_numbers & title_numbers)
        / len(query_numbers)
        if query_numbers else np.nan
    )

    return (
        len(query),
        len(title),
        len(query.split()),
        len(title.split()),
        int(bool(query) and query == title),
        int(bool(query) and query in title),
        query_coverage,
        title_coverage,
        jaccard,
        number_coverage,
        int(bool(query_numbers)),
        int(bool(title_numbers))
    )

TEXT_FEATURES = [
    'query_len',
    'title_len',
    'query_words',
    'title_words',
    'exact_match',
    'query_in_title',
    'query_coverage',
    'title_coverage',
    'jaccard',
    'number_coverage',
    'query_has_number',
    'title_has_number'
]


def add_text_features(df):

    queries = df['query'].fillna('')
    titles = df['title'].fillna('')

    result = np.empty(
        (len(df), len(TEXT_FEATURES)),
        dtype=np.float32
    )

    for i, (query, title) in enumerate(
        zip(queries, titles)
    ):
        result[i] = calculate_text_features(
            query, title
        )

    for i, col in enumerate(TEXT_FEATURES):
        df[col] = result[:, i]

    return df
def add_personalization_features(df):

    # Previous interactions
    df['has_viewed_item'] = (
        df['user_item_views_7d'].gt(0).astype('int8')
    )

    df['has_viewed_category'] = (
        df['user_logcat_views_7d'].gt(0).astype('int8')
    )

    # Share of views related to the current item
    df['user_item_view_share'] = (
        df['user_item_views_7d']
        / df['user_views_7d'].replace(0, np.nan)
    ).astype('float32')

    # Personalized price deviation
    df['personal_price_abs_deviation'] = (
        df['price_vs_user_logcat_median_7d']
        .abs()
        .astype('float32')
    )

    groups = df.groupby('search_id', sort=False)

    df['personal_price_rank'] = (
        groups['personal_price_abs_deviation']
        .rank(pct=True, method='average')
        .astype('float32')
    )

    df['personal_price_minus_best'] = (
        df['personal_price_abs_deviation']
        - groups['personal_price_abs_deviation']
        .transform('min')
    ).astype('float32')

    # Recency features
    df['item_recency_rank'] = (
        groups['user_item_hours_since_view']
        .rank(pct=True, method='average')
        .astype('float32')
    )

    df['category_recency_rank'] = (
        groups['user_logcat_hours_since_view']
        .rank(pct=True, method='average')
        .astype('float32')
    )

    # Missing information indicators
    df['has_item_recency'] = (
        df['user_item_hours_since_view']
        .notna()
        .astype('int8')
    )

    df['has_personal_price'] = (
        df['price_vs_user_logcat_median_7d']
        .notna()
        .astype('int8')
    )

    return df
def fit_tfidf_vectorizers(df, sample_size=200_000):

    sample = df.sample(
        n=min(sample_size, len(df)),
        random_state=42
    )

    corpus = pd.concat([
        sample['query'],
        sample['title']
    ], ignore_index=True).fillna('')

    corpus = corpus.map(normalize_text)

    word_vectorizer = TfidfVectorizer(
        analyzer='word',
        ngram_range=(1, 2),
        min_df=3,
        max_features=100_000,
        token_pattern=r'(?u)\b\w+\b',
        dtype=np.float32,
        norm='l2'
    )

    char_vectorizer = TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=(2, 4),
        min_df=5,
        max_features=150_000,
        dtype=np.float32,
        norm='l2'
    )

    word_vectorizer.fit(corpus)
    char_vectorizer.fit(corpus)

    return word_vectorizer, char_vectorizer

def calculate_tfidf_similarity(
    df,
    vectorizer,
    batch_size=30_000
):

    similarities = np.empty(
        len(df),
        dtype=np.float32
    )

    for start in range(0, len(df), batch_size):

        end = min(start + batch_size, len(df))

        batch = df.iloc[start:end]

        queries = (
            batch['query']
            .fillna('')
            .map(normalize_text)
        )

        titles = (
            batch['title']
            .fillna('')
            .map(normalize_text)
        )

        query_matrix = vectorizer.transform(queries)
        title_matrix = vectorizer.transform(titles)

        scores = np.asarray(
            query_matrix.multiply(title_matrix)
            .sum(axis=1)
        ).ravel()

        similarities[start:end] = scores

    return np.clip(similarities, 0, 1)

ADVANCED_TEXT_FEATURES = [
    'word_tfidf_similarity',
    'char_tfidf_similarity',
    'word_tfidf_rank',
    'char_tfidf_rank',
    'jaccard_rank',
    'query_coverage_rank',
    'title_coverage_rank'
]


def add_advanced_text_features(
    df,
    word_vectorizer,
    char_vectorizer
):

    df['word_tfidf_similarity'] = (
        calculate_tfidf_similarity(
            df, word_vectorizer
        )
    )

    df['char_tfidf_similarity'] = (
        calculate_tfidf_similarity(
            df, char_vectorizer
        )
    )

    groups = df.groupby('search_id', sort=False)

    rank_features = {
        'word_tfidf_similarity': 'word_tfidf_rank',
        'char_tfidf_similarity': 'char_tfidf_rank',
        'jaccard': 'jaccard_rank',
        'query_coverage': 'query_coverage_rank',
        'title_coverage': 'title_coverage_rank'
    }

    for source, destination in rank_features.items():

        df[destination] = (
            groups[source]
            .rank(pct=True, method='average')
            .astype('float32')
        )

    return df