import numpy as np
import pandas as pd


def ndcg_at_k(df, score_col='score', k=10):

    df = df[['search_id', 'item_id', 'target', score_col]].copy()
    df['item_id'] = df['item_id'].astype(str)

    # DCG
    ranked_df = df.sort_values(
        ['search_id', score_col, 'item_id'],
        ascending=[True, False, True]
    )

    ranked_df['position'] = ranked_df.groupby('search_id').cumcount()
    ranked_df = ranked_df.loc[ranked_df['position'] < k].copy()

    ranked_df['dcg_contrib'] = (
        ranked_df['target'] / np.log2(ranked_df['position'] + 2)
    )

    dcg_per_search = ranked_df.groupby('search_id')['dcg_contrib'].sum()

    # IDCG
    ideal_df = df.sort_values(
        ['search_id', 'target', 'item_id'],
        ascending=[True, False, True]
    )

    ideal_df['position'] = ideal_df.groupby('search_id').cumcount()
    ideal_df = ideal_df.loc[ideal_df['position'] < k].copy()

    ideal_df['idcg_contrib'] = (
        ideal_df['target'] / np.log2(ideal_df['position'] + 2)
    )

    idcg_per_search = ideal_df.groupby('search_id')['idcg_contrib'].sum()

    # Combine DCG and IDCG
    ndcg_df = pd.DataFrame({
        'dcg': dcg_per_search,
        'idcg': idcg_per_search
    })

    ndcg_df = ndcg_df[ndcg_df['idcg'] > 0]

    if ndcg_df.empty:
        return 0.0

    ndcg_per_search = ndcg_df['dcg'] / ndcg_df['idcg']
    return ndcg_per_search.mean()