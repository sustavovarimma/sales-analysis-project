import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import scipy.stats as stats

# Загрузка данных
# Пример с синтетическими данными
data = {
    'age': np.random.randint(18, 70, 1000),
    'tenure': np.random.randint(1, 60, 1000),
    'monthly_charges': np.random.normal(50, 20, 1000),
    'total_charges': np.random.normal(2000, 1000, 1000),
    'contract_type': np.random.choice(['Monthly', 'Yearly', 'Two-Year'], 1000),
    'payment_method': np.random.choice(['Credit', 'Debit', 'Bank Transfer'], 1000),
    'churn': np.random.choice([0, 1], 1000, p=[0.7, 0.3])
}

df = pd.DataFrame(data)

# Предобработка
print("=== ПРЕДОБРАБОТКА ДАННЫХ ===")
print(f"Размер данных: {df.shape}")
print(f"\nТипы данных:\n{df.dtypes}")
print(f"\nПропуски:\n{df.isnull().sum()}")

# Кодирование категориальных переменных
le = LabelEncoder()
df['contract_encoded'] = le.fit_transform(df['contract_type'])
df['payment_encoded'] = le.fit_transform(df['payment_method'])

# Удаляем исходные категориальные колонки
df_clean = df.drop(['contract_type', 'payment_method'], axis=1)

print(f"\nПосле очистки: {df_clean.shape}")
# Базовая статистика
print("=== БАЗОВАЯ СТАТИСТИКА ===")
print(df_clean.describe())

# Визуализация распределений
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Гистограммы
axes[0,0].hist(df_clean['age'], bins=30, alpha=0.7)
axes[0,0].set_title('Распределение возраста')

axes[0,1].hist(df_clean['monthly_charges'], bins=30, alpha=0.7)
axes[0,1].set_title('Распределение ежемесячных платежей')

axes[0,2].hist(df_clean['tenure'], bins=30, alpha=0.7)
axes[0,2].set_title('Распределение времени клиента')

# Boxplot для выбросов
sns.boxplot(data=df_clean[['monthly_charges', 'total_charges']], ax=axes[1,0])
axes[1,0].set_title('Выбросы в платежах')

# Распределение оттока
churn_counts = df_clean['churn'].value_counts()
axes[1,1].pie(churn_counts, labels=['Не ушли', 'Ушли'], autopct='%1.1f%%')
axes[1,1].set_title('Распределение оттока')

# Корреляционная матрица
corr_matrix = df_clean.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=axes[1,2])
axes[1,2].set_title('Матрица корреляций')

plt.tight_layout()
plt.show()

# Анализ пропусков
print("\n=== АНАЛИЗ ПРОПУСКОВ ===")
print(df_clean.isnull().sum())
print("=== СТАТИСТИЧЕСКИЙ АНАЛИЗ ===")

# Разделяем данные на группы для тестов
churn_0 = df_clean[df_clean['churn'] == 0]['monthly_charges']
churn_1 = df_clean[df_clean['churn'] == 1]['monthly_charges']

# Проверка на нормальность (тест Шапиро-Уилка)
stat1, p1 = stats.shapiro(churn_0)
stat2, p2 = stats.shapiro(churn_1)

print(f"Тест на нормальность для группы без оттока: p-value = {p1:.4f}")
print(f"Тест на нормальность для группы с оттоком: p-value = {p2:.4f}")

# Дерево решений для выбора теста
if p1 > 0.05 and p2 > 0.05:
    # Параметрический тест (нормальное распределение)
    t_stat, p_value = stats.ttest_ind(churn_0, churn_1)
    print(f"\nT-тест: p-value = {p_value:.4f}")
    if p_value < 0.05:
        print("✅ Статистически значимая разница в платежах между группами")
    else:
        print("❌ Нет значимой разницы в платежах между группами")
else:
    # Непараметрический тест
    u_stat, p_value = stats.mannwhitneyu(churn_0, churn_1)
    print(f"\nU-тест Манна-Уитни: p-value = {p_value:.4f}")
    if p_value < 0.05:
        print("✅ Статистически значимая разница в платежах между группами")
    else:
        print("❌ Нет значимой разницы в платежах между группами")

# Хи-квадрат для категориальных данных
contingency_table = pd.crosstab(df['contract_type'], df['churn'])
chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
print(f"\nХи-квадрат тест для типа контракта: p-value = {p_value:.4f}")
print("=== МОДЕЛИРОВАНИЕ ===")

# Подготовка данных для ML
X = df_clean.drop('churn', axis=1)
y = df_clean['churn']

# Разделение на train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Масштабирование числовых признаков
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")

# Обучение нескольких моделей
models = {
    'Logistic Regression': LogisticRegression(),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    print(f"\n--- {name} ---")

    # Обучение
    model.fit(X_train_scaled, y_train)

    # Предсказания
    y_pred = model.predict(X_test_scaled)

    # Оценка качества
    print(classification_report(y_test, y_pred))

    # Сохраняем результаты
    results[name] = {
        'model': model,
        'predictions': y_pred,
        'feature_importance': model.feature_importances_ if hasattr(model, 'feature_importances_') else None
    }

# Важность признаков для Random Forest
if results['Random Forest']['feature_importance'] is not None:
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': results['Random Forest']['feature_importance']
    }).sort_values('importance', ascending=False)

    print("\n=== ВАЖНОСТЬ ПРИЗНАКОВ (Random Forest) ===")
    print(feature_importance)
    print("=== ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ ===")

    # Создаем дашборд с результатами
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. Матрица ошибок
    cm = confusion_matrix(y_test, results['Random Forest']['predictions'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
    axes[0, 0].set_title('Матрица ошибок (Random Forest)')
    axes[0, 0].set_xlabel('Предсказанный класс')
    axes[0, 0].set_ylabel('Истинный класс')

    # 2. Важность признаков
    sns.barplot(data=feature_importance.head(5), x='importance', y='feature', ax=axes[0, 1])
    axes[0, 1].set_title('Топ-5 самых важных признаков')

    # 3. Сравнение моделей по точности
    accuracy_scores = []
    model_names = []

    for name, result in results.items():
        accuracy = (result['predictions'] == y_test).mean()
        accuracy_scores.append(accuracy)
        model_names.append(name)

    sns.barplot(x=model_names, y=accuracy_scores, ax=axes[1, 0])
    axes[1, 0].set_title('Сравнение точности моделей')
    axes[1, 0].set_ylabel('Accuracy')

    # 4. Распределение вероятностей оттока
    rf_model = results['Random Forest']['model']
    if hasattr(rf_model, 'predict_proba'):
        y_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
        axes[1, 1].hist([y_proba[y_test == 0], y_proba[y_test == 1]],
                        bins=20, alpha=0.7, label=['Не ушли', 'Ушли'], stacked=True)
        axes[1, 1].set_title('Распределение вероятностей оттока')
        axes[1, 1].set_xlabel('Вероятность оттока')
        axes[1, 1].set_ylabel('Количество')
        axes[1, 1].legend()

    plt.tight_layout()
    plt.show()

    # Ключевые выводы
    print("\n" + "=" * 50)
    print("📊 КЛЮЧЕВЫЕ ВЫВОДЫ:")
    print("=" * 50)
    print(f"1. Лучшая модель: {max(results.items(), key=lambda x: (x[1]['predictions'] == y_test).mean())[0]}")
    print(f"2. Точность лучшей модели: {max(accuracy_scores):.3f}")
    print(f"3. Самый важный признак: {feature_importance.iloc[0]['feature']}")
    print(f"4. Размер эффекта для monthly_charges: {abs(churn_1.mean() - churn_0.mean()):.2f}")