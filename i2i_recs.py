import pandas as pd
import numpy as np
from collections import defaultdict, Counter
import gc

np.random.seed(822)

def get_candidates_fast(anchor, user_id):
    meta = item_to_meta.get(anchor)
    if not meta: return []
    
    mc_rg = str(meta['microcat_id']) + "_" + str(meta['region_id'])
    valid_pool = grouped_catalog.get(mc_rg, [])
    valid_pool_set = set(valid_pool)
    contact_set = contacts_dict.get(user_id, set())
    
    cands = []
    anchor_covis = covis.get(anchor, {})
    top_covis = sorted(anchor_covis.items(), key=lambda x: x[1], reverse=True)[:50]
    for item, score in top_covis:
        if item in valid_pool_set and item not in contact_set and item != anchor:
            cands.append((item, score * 10 + 100, 'covis'))
            

    if len(cands) < 50:
        pool_with_pop = [(item, local_pop_dict.get((mc_rg, item), 0)) for item in valid_pool[:1000]]
        pool_with_pop.sort(key=lambda x: x[1], reverse=True)
        
        for item, pop_score in pool_with_pop:
            if item not in contact_set and item != anchor and item not in [c[0] for c in cands]:
                cands.append((item, pop_score, 'pop'))
                if len(cands) >= 50: break
                
    if len(cands) < 50:
        for item in valid_pool[:500]:
            if item not in contact_set and item != anchor and item not in [c[0] for c in cands]:
                cands.append((item, 0.0, 'pool'))
                if len(cands) >= 50: break
                    
    return cands



catalog = pd.read_parquet('catalog.parquet')
requests = pd.read_parquet('requests.parquet')
history = pd.read_parquet(
    'history.parquet', 
    columns=['user_id', 'item_id', 'event_type', 'event_time_offset_us']
)

#Приводим данные к другому типу для экономии памяти
history['user_id'] = history['user_id'].astype('int32')
history['item_id'] = history['item_id'].astype('int32')
history['event_type'] = history['event_type'].astype('category')

gc.collect()
print("Данные загружены.")

catalog['region_id'] = catalog['region_id'].astype(str)
item_to_meta = catalog.set_index('item_id')[['microcat_id', 'region_id']].to_dict('index')


catalog['mc_rg'] = catalog['microcat_id'].astype(str) + "_" + catalog['region_id']
grouped_catalog = catalog.groupby('mc_rg')['item_id'].apply(list).to_dict()

print("Каталог загружен.")

test_items = set(requests['anchor_item_id'].unique())
history_filtered = history[history['item_id'].isin(test_items)].copy()

weights = {'view': 1.0, 'favorite': 3.0, 'first_text_message': 10.0}
history_filtered['w'] = history_filtered['event_type'].map(weights)

covis = defaultdict(Counter)
history_filtered = history_filtered.sort_values(['user_id', 'event_time_offset_us'])

for uid, grp in history_filtered.groupby('user_id'):
    items = grp['item_id'].values
    ws = grp['w'].values
    n = len(items)
    if n < 2: continue

    if n > 20:
        items = items[-20:]
        ws = ws[-20:]
        n = 20
        
    for i in range(n):
        for j in range(i+1, n):
            if items[i] != items[j]:
                covis[items[i]][items[j]] += ws[i] * ws[j]
                covis[items[j]][items[i]] += ws[i] * ws[j]

print("Co-visitation построена.")

pop_items = history_filtered.groupby('item_id').size().sort_values(ascending=False).index.tolist()

test_users = set(requests['user_id'].unique())
contacts_full = pd.read_parquet(
    'history.parquet', 
    columns=['user_id', 'item_id', 'event_type'],
    filters=[('user_id', 'in', list(test_users))]
)
contacts_full = contacts_full[contacts_full['event_type'] == 'first_text_message']
contacts_dict = contacts_full.groupby('user_id')['item_id'].apply(set).to_dict()
print("Контакты загружены.")

#Используем также локальную популярность айтемов
history_filtered['mc_rg'] = history_filtered['item_id'].map(
    lambda x: str(item_to_meta[x]['microcat_id']) + "_" + str(item_to_meta[x]['region_id']) if x in item_to_meta else None
)
local_pop = history_filtered.groupby(['mc_rg', 'item_id']).size().reset_index(name='cnt')
local_pop_dict = local_pop.set_index(['mc_rg', 'item_id'])['cnt'].to_dict()


print("Формируем answer.csv.")
answers = []
for _, row in requests.iterrows():
    rid = row['request_id']
    anchor = row['anchor_item_id']
    uid = row['user_id']
    
    cands = get_candidates_fast(anchor, uid)
    
    if not cands:
        answers.append({'request_id': rid, 'item_ids': ''})
        continue
        
    cands_sorted = sorted(cands, key=lambda x: (x[2] == 'covis', x[1]), reverse=True)
    top10 = [str(c[0]) for c in cands_sorted[:10]]
    
    if len(top10) < 10:
        meta = item_to_meta.get(anchor)
        if meta:
            mc_rg = str(meta['microcat_id']) + "_" + str(meta['region_id'])
            pool = grouped_catalog.get(mc_rg, [])
            for item in pool:
                if item != anchor and str(item) not in top10:
                    top10.append(str(item))
                    if len(top10) == 10: break
                    
    answers.append({'request_id': rid, 'item_ids': ' '.join(top10)})

ans_df = pd.DataFrame(answers)
ans_df.to_csv('answer.csv', index=False, encoding='utf-8')
print("Рекомендации сформированы.")