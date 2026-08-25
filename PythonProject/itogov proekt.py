import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ========== ЗАГРУЗКА ДАННЫХ (исправленные пути) ==========
products = pd.read_excel(r'C:\Users\susta\OneDrive\Desktop\products.xlsx')
orders = pd.read_excel(r'C:\Users\susta\OneDrive\Desktop\orders.xlsx')
merged_df = products.merge(orders, on='product_id')

print("=" * 60)
print("РЕЗУЛЬТАТЫ АНАЛИЗА ДАННЫХ")
print("=" * 60)

print("\n1. merged_df (первые 5 строк):")
print(merged_df.head())

# ========== САМАЯ ХОДОВАЯ ТОВАРНАЯ ГРУППА ==========
df = merged_df.groupby('level1').agg({'quantity': 'sum'}).reset_index().sort_values('quantity', ascending=False)

print("\n2. САМАЯ ХОДОВАЯ ТОВАРНАЯ ГРУППА (ТОП-5):")
print(df.head())

# График 1
plt.figure(figsize=(10, 6))
plot = sns.barplot(x=df['level1'], y=df['quantity'])
plt.setp(plot.get_xticklabels(), rotation=90)
plot.set(xlabel='Название категории', ylabel='Количество проданного товара')
plt.title('Продажи по категориям')
plt.tight_layout()
plt.show()

# ========== РАСПРЕДЕЛЕНИЕ ПРОДАЖ ПО ПОДКАТЕГОРИЯМ ==========
df2 = merged_df.groupby(['level1', 'level2']).agg({'quantity': 'sum'}).reset_index().sort_values('quantity', ascending=False)

print("\n3. РАСПРЕДЕЛЕНИЕ ПРОДАЖ ПО ПОДКАТЕГОРИЯМ (ТОП-5):")
print(df2.head())

# ========== СРЕДНИЙ ЧЕК ==========
avg_check = orders[orders['accepted_at'].dt.strftime('%Y-%m-%d') == '2022-01-13'].groupby('order_id').apply(
    lambda x: (x['price'] * x['quantity']).sum(), include_groups=False).mean()

print(f"\n4. СРЕДНИЙ ЧЕК ЗА 2022-01-13: {avg_check:.2f} руб")

# ========== ДОЛЯ ПРОМО В КАТЕГОРИИ "СЫРЫ" ==========
df_promo = merged_df[merged_df['level1'] == 'Сыры'].copy()
df_promo['is_promo'] = (df_promo['regular_price'] > df_promo['price'])

promo_share = df_promo[df_promo['is_promo'] == True]['quantity'].sum() / df_promo['quantity'].sum()
print(f"\n5. ДОЛЯ ПРОМО В КАТЕГОРИИ 'СЫРЫ': {promo_share:.1%}")

# Круговая диаграмма промо
m = {True: 'Промо', False: 'Не промо'}
df_promo_plot = df_promo.groupby('is_promo')['quantity'].sum().reset_index()
df_promo_plot['is_promo'] = df_promo_plot['is_promo'].map(m)

plt.figure()
plt.pie(df_promo_plot['quantity'], labels=df_promo_plot['is_promo'], autopct='%.0f%%')
plt.title('Доля промо в категории "Сыры"')
plt.show()

# ========== МАРЖА ПО КАТЕГОРИЯМ ==========
def calc_margin(x):
    d = {}
    d['margin_rub'] = sum((x['price'] - x['cost_price']) * x['quantity'])
    d['margin_perc'] = d['margin_rub'] / sum(x['price'] * x['quantity']) * 100
    return pd.Series(d, index=['margin_rub', 'margin_perc'])

df_margin = merged_df.groupby('level1').apply(calc_margin, include_groups=False).reset_index()

print("\n6. МАРЖА ПО КАТЕГОРИЯМ (ТОП-10 ПО РУБЛЯМ):")
print(df_margin.sort_values('margin_rub', ascending=False).head(10))

# График маржи (рубли)
df_margin_plot = df_margin.sort_values('margin_rub', ascending=False)
plt.figure(figsize=(10, 8))
plot = sns.barplot(data=df_margin_plot, y='level1', x='margin_rub', orient='h')
plot.set(xlabel='Маржа (руб)', ylabel='Категория товара')
plt.title('Маржа по категориям (рубли)')
plt.tight_layout()
plt.show()

# График маржи (%)
plt.figure(figsize=(10, 8))
plot2 = sns.barplot(data=df_margin_plot, y='level1', x='margin_perc', orient='h')
plot2.set(xlabel='Маржа (%)', ylabel='Категория товара')
plt.title('Маржа по категориям (%)')
plt.tight_layout()
plt.show()

# ========== ABC-АНАЛИЗ ==========
print("\n7. ABC-АНАЛИЗ ПО ПОДКАТЕГОРИЯМ:")

df_abc = merged_df.groupby('level2').apply(lambda x: pd.Series({
    'price': (x['price'] * x['quantity']).sum(),
    'quantity': x['quantity'].sum()
}), include_groups=False).reset_index()

df_abc = df_abc.sort_values('price', ascending=False)
df_abc['price_contribution'] = df_abc['price'] / sum(df_abc['price'])
df_abc['price_cumsum'] = df_abc['price_contribution'].cumsum()

def set_abc(x):
    if x < 0.8:
        return 'A'
    elif x < 0.95:
        return 'B'
    else:
        return 'C'

df_abc['ABC_price'] = df_abc['price_cumsum'].apply(set_abc)

df_abc = df_abc.sort_values('quantity', ascending=False)
df_abc['quantity_contribution'] = df_abc['quantity'] / sum(df_abc['quantity'])
df_abc['quantity_cumsum'] = df_abc['quantity_contribution'].cumsum()
df_abc['ABC_quantity'] = df_abc['quantity_cumsum'].apply(set_abc)

df_abc['ABC_join'] = df_abc.filter(like='ABC').apply(' '.join, axis=1)

print("\n7a. Распределение ABC-категорий:")
print(df_abc['ABC_join'].value_counts().sort_index())

print("\n7б. ТОП-10 подкатегорий по ABC-анализу:")
print(df_abc[['level2', 'price', 'quantity', 'ABC_join']].head(10))

print("\n" + "=" * 60)
print("АНАЛИЗ ЗАВЕРШЁН!")
print("=" * 60)