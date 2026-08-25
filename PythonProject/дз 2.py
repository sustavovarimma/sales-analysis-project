def number_to_text(num):
    """Преобразует число в текстовый вид"""
    numbers_text = {
        0: 'ноль', 1: 'один', 2: 'два', 3: 'три', 4: 'четыре',
        5: 'пять', 6: 'шесть', 7: 'семь', 8: 'восемь', 9: 'девять',
        10: 'десять', 11: 'одиннадцать', 12: 'двенадцать', 13: 'тринадцать',
        14: 'четырнадцать', 15: 'пятнадцать', 16: 'шестнадцать',
        17: 'семнадцать', 18: 'восемнадцать', 19: 'девятнадцать',
        20: 'двадцать'
    }

    if num in numbers_text:
        return numbers_text[num]
    else:
        return str(num)


def string_to_number(text):
    """Преобразует текстовое представление числа в числовое"""
    text_lower = text.lower().strip()

    text_to_number = {
        'ноль': 0, 'один': 1, 'два': 2, 'три': 3, 'четыре': 4,
        'пять': 5, 'шесть': 6, 'семь': 7, 'восемь': 8, 'девять': 9,
        'десять': 10
    }

    if text_lower in text_to_number:
        return text_to_number[text_lower]
    else:
        try:
            return int(text)
        except ValueError:
            return None


def calculate_operation(num1, num2, operation):
    """Выполняет математическую операцию"""
    if operation == '+':
        return num1 + num2
    elif operation == '-':
        return num1 - num2
    elif operation == '*':
        return num1 * num2
    elif operation == '/':
        if num2 == 0:
            return None  # Деление на ноль
        return num1 / num2
    else:
        return None


def main():
    print("=== Калькулятор с текстовым выводом ===")
    print("Доступные операции: +, -, *, /")
    print("Используйте числа от 0 до 10\n")

    while True:
        try:
            # Ввод первого числа
            input1 = input("Введите первое число (текстом или цифрой): ")
            num1 = string_to_number(input1)

            if num1 is None or num1 < 0 or num1 > 10:
                print("Ошибка: введите число от 0 до 10!")
                continue

            # Ввод операции
            operation = input("Введите операцию (+, -, *, /): ").strip()
            if operation not in ['+', '-', '*', '/']:
                print("Ошибка: неверная операция!")
                continue

            # Ввод второго числа
            input2 = input("Введите второе число (текстом или цифрой): ")
            num2 = string_to_number(input2)

            if num2 is None or num2 < 0 or num2 > 10:
                print("Ошибка: введите число от 0 до 10!")
                continue

            # Выполнение операции
            result = calculate_operation(num1, num2, operation)

            if result is None:
                print("Ошибка: деление на ноль!")
                continue

            # Проверка на выход за пределы 0-20
            if result < 0 or result > 20:
                print(f"Результат: {result} (выходит за пределы текстового представления)")
            else:
                # Преобразование результата в текст
                result_text = number_to_text(result)
                print(f"Результат: {num1} {operation} {num2} = {result} ({result_text})")

            # Запрос на продолжение
            again = input("\nХотите выполнить еще одну операцию? (да/нет): ").lower()
            if again not in ['да', 'д', 'yes', 'y']:
                print("До свидания!")
                break
            print()

        except KeyboardInterrupt:
            print("\n\nПрограмма завершена.")
            break
        except Exception as e:
            print(f"Произошла ошибка: {e}")


# Дополнительная функция для демонстрации
def demonstrate_operations():
    """Демонстрация работы программы"""
    print("=== Демонстрация работы ===")

    examples = [
        ("три", "+", "два"),
        ("5", "-", "один"),
        ("четыре", "*", "2"),
        ("10", "/", "пять"),
        ("7", "+", "3")
    ]

    for num1_str, op, num2_str in examples:
        num1 = string_to_number(num1_str)
        num2 = string_to_number(num2_str)
        result = calculate_operation(num1, num2, op)

        if result is not None and 0 <= result <= 20:
            result_text = number_to_text(result)
            print(f"{num1_str} {op} {num2_str} = {result} ({result_text})")
        else:
            print(f"{num1_str} {op} {num2_str} = {result}")


if __name__ == "__main__":
    # Запуск демонстрации
    demonstrate_operations()
    print("\n")

    # Запуск основной программы
    main()