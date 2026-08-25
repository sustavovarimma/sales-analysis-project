import pandas as pd
import os
import glob
from pathlib import Path
from datetime import datetime
import re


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
            # Извлекаем дату из названия файла
            filename = os.path.basename(file_path)
            date_match = re.search(r'(\d{4}-\d{2}-\d{2})', filename)

            if date_match:
                file_date_str = date_match.group(1)
                file_date = pd.to_datetime(file_date_str, format='%Y-%m-%d')
                print(f"  📅 Дата из названия файла: {file_date_str}")
            else:
                file_date = None
                file_date_str = None

            # Читаем файл с разделителем ';'
            df = pd.read_csv(file_path, sep=';', encoding='utf-8')

            # Приводим колонки к нижнему регистру
            df.columns = df.columns.str.lower().str.strip()

            # Ищем колонку с продуктами (может называться product, product_3, товар и т.д.)
            product_col = None
            for col in df.columns:
                if 'product' in col or 'товар' in col:
                    product_col = col
                    break

            # Ищем колонку с ценой (price, cost, сумма и т.д.)
            price_col = None
            for col in df.columns:
                if 'price' in col or 'cost' in col or 'сумма' in col:
                    price_col = col
                    break

            # Проверяем наличие колонки с продуктом
            if product_col is not None:
                # Переименовываем колонку с продуктом
                if product_col != 'product':
                    df.rename(columns={product_col: 'product'}, inplace=True)

                # Добавляем дату, если её нет
                if 'date' not in df.columns and file_date is not None:
                    df['date'] = file_date
                    print(f"  ✅ Добавлена дата из названия файла: {file_date_str}")
                elif 'date' in df.columns:
                    # Пробуем преобразовать существующую дату
                    df['date'] = pd.to_datetime(df['date'], errors='coerce')
                    # Если все даты некорректны, используем дату из названия
                    if df['date'].isna().all() and file_date is not None:
                        df['date'] = file_date
                        print(f"  ✅ Использована дата из названия файла (внутренняя дата некорректна)")

                # Удаляем строки с некорректными датами
                df = df.dropna(subset=['date'])

                # Переименовываем колонку с ценой, если нашли
                if price_col is not None and price_col != 'price':
                    df.rename(columns={price_col: 'price'}, inplace=True)

                # Создаем колонку total, если её нет
                if 'total' not in df.columns:
                    if 'quantity' in df.columns and 'price' in df.columns:
                        df['total'] = df['quantity'] * df['price']
                    elif 'price' in df.columns:
                        df['quantity'] = 1
                        df['total'] = df['price']
                    else:
                        # Если нет цены, ищем в числовых колонках
                        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
                        if len(numeric_cols) > 0:
                            # Берем первую числовую колонку как цену
                            df['price'] = df[numeric_cols[0]]
                            df['quantity'] = 1
                            df['total'] = df['price']
                            print(f"  ℹ️ Использована колонка '{numeric_cols[0]}' как цена")
                        else:
                            df['price'] = 0
                            df['quantity'] = 1
                            df['total'] = 0

                # Если нет колонки quantity, создаем
                if 'quantity' not in df.columns:
                    df['quantity'] = 1

                # Если нет колонки price, создаем
                if 'price' not in df.columns:
                    if 'cost' in df.columns:
                        df['price'] = df['cost']
                    else:
                        df['price'] = 0

                if len(df) > 0:
                    all_data.append(df)
                    processed_files += 1
                    print(f"  ✅ Обработан: {os.path.basename(file_path)} ({len(df)} записей)")
                else:
                    skipped_files.append(os.path.basename(file_path))
                    print(f"  ⚠️ Пропущен (все даты некорректны): {os.path.basename(file_path)}")
            else:
                skipped_files.append(os.path.basename(file_path))
                print(f"  ⚠️ Пропущен (нет колонки с продуктами): {os.path.basename(file_path)}")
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
    if len(combined_df) > 0:
        print(f"📊 Уникальных продуктов: {combined_df['product'].nunique()}")
        print(f"📅 Период: {combined_df['date'].min()} - {combined_df['date'].max()}")
        print(f"💰 Общая сумма: {combined_df['total'].sum():.2f} руб.")
        print(f"📈 Средняя сумма: {combined_df['total'].mean():.2f} руб.")
        print(f"📊 Медианная сумма: {combined_df['total'].median():.2f} руб.")
    else:
        print("⚠️ Нет данных для отображения статистики")

    return combined_df


# ============================================
# ЗАПУСК ФУНКЦИИ
# ============================================

src_folder = 'reports-main'
dest_folder = 'comb_reports'

try:
    print("🚀 ЗАПУСК ОБРАБОТКИ ДАННЫХ")
    print("=" * 60)
    df_result = process_files(src_folder, dest_folder)

    if len(df_result) > 0:
        # Показываем первые и последние строки
        print("\n" + "=" * 60)
        print("📄 ПЕРВЫЕ 5 СТРОК РЕЗУЛЬТАТА:")
        print("=" * 60)
        print(df_result.head())

        print("\n" + "=" * 60)
        print("📄 ПОСЛЕДНИЕ 5 СТРОК РЕЗУЛЬТАТА:")
        print("=" * 60)
        print(df_result.tail())

        # Дополнительная статистика
        print("\n" + "=" * 60)
        print("📊 СТАТИСТИКА ПО ПРОДУКТАМ (ТОП-10):")
        print("=" * 60)
        top_products = df_result.groupby('product').agg({
            'quantity': 'sum',
            'total': 'sum'
        }).sort_values('total', ascending=False).head(10).round(2)
        print(top_products)

        print("\n" + "=" * 60)
        print("📅 СТАТИСТИКА ПО ДНЯМ:")
        print("=" * 60)
        daily_stats = df_result.groupby('date').agg({
            'total': ['sum', 'count', 'mean'],
            'quantity': 'sum'
        }).round(2)
        daily_stats.columns = ['Выручка', 'Кол-во транзакций', 'Средний чек', 'Кол-во товаров']
        print(daily_stats)

        # Проверяем файл
        output_file = os.path.join(dest_folder, 'combined_data.csv')
        if os.path.exists(output_file):
            print(f"\n✅ Файл успешно создан: {output_file}")
            print(f"📊 Размер файла: {os.path.getsize(output_file):,} байт")
    else:
        print("\n⚠️ Данные не найдены. Проверьте исходные файлы.")

    print("\n" + "=" * 60)
    print("✅ РАБОТА ЗАВЕРШЕНА!")
    print("=" * 60)

except Exception as e:
    print(f"\n❌ ОШИБКА: {e}")
    import traceback

    traceback.print_exc()