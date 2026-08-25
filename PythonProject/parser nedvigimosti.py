import requests
import pandas as pd


def simple_real_estate_parser():
    """
    Упрощенный парсер данных о недвижимости
    """
    # Здесь можно использовать API или упрощенный парсинг
    manual_data = []

    print("📝 Ручной ввод данных о новостройках")
    print("=" * 50)

    while True:
        print(f"\nОбъект {len(manual_data) + 1}:")

        developer = input("Застройщик: ")
        if not developer:
            break

        project_name = input("Название ЖК: ")
        district = input("Район: ")
        property_class = input("Класс (Эконом/Комфорт/Бизнес): ")
        total_area = float(input("Общая площадь (м²): "))
        rooms = int(input("Количество комнат: "))
        price = float(input("Цена (руб): "))
        completion_year = int(input("Год сдачи: "))

        data = {
            'developer': developer,
            'project_name': project_name,
            'district': district,
            'property_class': property_class,
            'total_area': total_area,
            'rooms': rooms,
            'price': price,
            'completion_year': completion_year,
            'price_per_sqm': price / total_area
        }

        manual_data.append(data)
        print("✅ Объект добавлен!")

        continue_input = input("Добавить еще объект? (y/n): ")
        if continue_input.lower() != 'y':
            break

    df = pd.DataFrame(manual_data)
    df.to_csv('manual_real_estate_data.csv', index=False, encoding='utf-8')
    print(f"\n✅ Данные сохранены! Всего объектов: {len(df)}")
    return df

# Запуск упрощенного парсера
# manual_data = simple_real_estate_parser()
