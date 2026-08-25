import pandas as pd
import os
import glob
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
import zipfile
import urllib.request

matplotlib.use('Agg')

try:
    from google.colab import sheets

    HAS_SHEETS = True
except ImportError:
    HAS_SHEETS = False


def download_and_extract_data(url, extract_to='.'):
    """
    Скачивает ZIP-архив и распаковывает его.
    """
    print("📥 СКАЧИВАНИЕ ДАННЫХ...")
    print("=" * 60)

    zip_filename = url.split('/')[-1]
    zip_path = os.path.join(extract_to, zip_filename)

    print(f"  Скачивание: {url}")
    urllib.request.urlretrieve(url, zip_path)
    print(f"  ✅ Скачано: {zip_path}")

    print(f"  Распаковка...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"  ✅ Распаковано в: {extract_to}")

    os.remove(zip_path)
    print(f"  🗑️ ZIP-архив удален")

    return extract_to


def process_files(src_folder, dest_folder):
    """
    Обрабатывает файлы чеков из src_folder и сохраняет объединенный чек в dest_folder.
    Сортировка по дате, затем по продукту.
    """

    # Проверяем существование исходной папки
    if not os.path.exists(src_folder):
        raise FileNotFoundError(f"Папка {src_folder} не найдена")

    # Создаем целевую папку, если её нет
    Path(dest_folder).mkdir(parents=True, exist_ok=True)

    # Ищем все CSV файлы в папке рекурсивно
    file_paths = glob.glob(os.path.join(src_folder, "**", "*.csv"), recursive=True)

    if not file_paths:
        raise ValueError(f"В папке {src_folder} не найдено CSV файлов")

    print(f"📁 Найдено файлов: {len(file_paths)}")

    # Список для хранения всех данных
    all_data = []
    processed_files = 0
    skipped_files = []

    # Читаем каждый файл
    for file_path in file_paths:
        try:
            # Читаем файл с разделителем ';'
            df = pd.read_csv(file_path, sep=';', encoding='utf-8')

            # Приводим колонки к нижнему регистру и убираем пробелы
            df.columns = df.columns.str.lower().str.strip()

            # Проверяем наличие колонок с датой и продуктом (похожие названия)
            date_col = None
            product_col = None
            quantity_col = None
            price_col = None

            for col in df.columns:
                if 'date' in col or 'дата' in col:
                    date_col = col
                if 'product' in col or 'товар' in col or 'название' in col:
                    product_col = col
                if 'quantity' in col or 'количество' in col or 'кол-во' in col:
                    quantity_col = col
                if 'price' in col or 'цена' in col or 'стоимость' in col:
                    price_col = col

            # Если есть нужные колонки, обрабатываем
            if date_col and product_col:
                # Переименовываем колонки для единообразия
                if date_col != 'date':
                    df.rename(columns={date_col: 'date'}, inplace=True)
                if product_col != 'product':
                    df.rename(columns={product_col: 'product'}, inplace=True)
                if quantity_col and quantity_col != 'quantity':
                    df.rename(columns={quantity_col: 'quantity'}, inplace=True)
                if price_col and price_col != 'price':
                    df.rename(columns={price_col: 'price'}, inplace=True)

                # Если нет колонки quantity или price, создаем их
                if 'quantity' not in df.columns:
                    df['quantity'] = 1  # По умолчанию 1
                if 'price' not in df.columns:
                    # Ищем колонку со стоимостью
                    cost_col = None
                    for col in df.columns:
                        if 'cost' in col or 'total' in col or 'сумма' in col:
                            cost_col = col
                            break
                    if cost_col:
                        df.rename(columns={cost_col: 'price'}, inplace=True)
                    else:
                        df['price'] = 0  # Если нет цены, ставим 0

                # Создаем колонку total (сумма = количество * цена)
                df['total'] = df['quantity'] * df['price']

                # Пробуем преобразовать дату
                try:
                    df['date'] = pd.to_datetime(df['date'], errors='coerce')
                except:
                    # Если не получилось, пробуем другие форматы
                    try:
                        df['date'] = pd.to_datetime(df['date'], format='%d.%m.%Y', errors='coerce')
                    except:
                        df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d', errors='coerce')

                # Удаляем строки с некорректной датой
                df = df.dropna(subset=['date'])

                if len(df) > 0:
                    all_data.append(df)
                    processed_files += 1
                    print(f"  ✅ Обработан: {os.path.basename(file_path)} ({len(df)} записей)")
                else:
                    skipped_files.append(os.path.basename(file_path))
                    print(f"  ⚠️ Пропущен (все даты некорректны): {os.path.basename(file_path)}")
            else:
                skipped_files.append(os.path.basename(file_path))
                print(f"  ⚠️ Пропущен (нет колонок date/product): {os.path.basename(file_path)}")
                print(f"     Колонки: {list(df.columns)}")

        except Exception as e:
            skipped_files.append(os.path.basename(file_path))
            print(f"  ❌ Ошибка чтения {os.path.basename(file_path)}: {e}")
            continue

    if not all_data:
        raise ValueError("Не удалось прочитать ни один файл с корректными данными")

    print(f"\n📊 Обработано файлов: {processed_files} из {len(file_paths)}")
    if skipped_files:
        print(f"⚠️ Пропущено файлов: {len(skipped_files)}")

    # Объединяем все данные
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"📊 Всего записей после объединения: {len(combined_df)}")

    # Проверяем наличие колонки total, если нет - создаем
    if 'total' not in combined_df.columns:
        if 'quantity' in combined_df.columns and 'price' in combined_df.columns:
            combined_df['total'] = combined_df['quantity'] * combined_df['price']
        else:
            combined_df['total'] = 0

    # Сортируем по дате, затем по продукту
    combined_df = combined_df.sort_values(['date', 'product'], ascending=[True, True])

    # Форматируем дату для сохранения
    combined_df['date'] = combined_df['date'].dt.strftime('%d.%m.%Y')

    # Переупорядочиваем колонки для удобства
    column_order = ['date', 'product', 'quantity', 'price', 'total']
    existing_columns = [col for col in column_order if col in combined_df.columns]
    other_columns = [col for col in combined_df.columns if col not in existing_columns]
    combined_df = combined_df[existing_columns + other_columns]

    # Сохраняем результат
    output_path = os.path.join(dest_folder, 'combined_data.csv')
    if os.path.exists(output_path):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_path = os.path.join(dest_folder, f'combined_data_backup_{timestamp}.csv')
        os.rename(output_path, backup_path)
        print(f"📦 Создана резервная копия: {os.path.basename(backup_path)}")

    combined_df.to_csv(output_path, sep=';', encoding='utf-8-sig', index=False)

    print(f"\n✅ Объединенный чек сохранен в: {output_path}")
    print(f"📊 Итоговое количество записей: {len(combined_df)}")
    print(f"📋 Колонки: {list(combined_df.columns)}")
    print(f"📊 Уникальных продуктов: {combined_df['product'].nunique()}")
    if len(combined_df) > 0:
        print(f"📅 Период: {combined_df['date'].min()} - {combined_df['date'].max()}")
        print(f"💰 Общая сумма: {combined_df['total'].sum():.2f} руб.")
        print(f"📈 Средняя сумма: {combined_df['total'].mean():.2f} руб.")
        print(f"📊 Медианная сумма: {combined_df['total'].median():.2f} руб.")
    else:
        print("⚠️ Нет данных для отображения статистики")

    return combined_df


# ============================================
# ЗАПУСК
# ============================================

DATA_URL = "https://github.com/vs8th/reports/archive/main.zip"
download_and_extract_data(DATA_URL, extract_to='.')

src_folder = 'reports-main'
dest_folder = 'comb_reports'

try:
    df_result = process_files(src_folder, dest_folder)

    if len(df_result) > 0:
        print("\n📄 ПЕРВЫЕ 5 СТРОК РЕЗУЛЬТАТА:")
        print(df_result.head())

        print("\n📄 ПОСЛЕДНИЕ 5 СТРОК РЕЗУЛЬТАТА:")
        print(df_result.tail())
    else:
        print("\n⚠️ Нет данных для отображения")

except Exception as e:
    print(f"\n❌ ОШИБКА: {e}")
    import traceback

    traceback.print_exc()