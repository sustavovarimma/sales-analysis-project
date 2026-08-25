import importlib
import inspect
import os


def find_function(module):
    """
    Находит первую пользовательскую функцию в модуле
    """
    for name, obj in inspect.getmembers(module):
        if inspect.isfunction(obj) and not name.startswith('_'):
            return name, obj
    return None, None


def run_tests():
    """
    Основная функция автопроверки
    """
    # Проверка наличия файлов
    if not os.path.exists('etalon.py'):
        with open('output.txt', 'w', encoding='utf-8') as f:
            f.write("Ошибка: файл etalon.py не найден")
        return

    if not os.path.exists('user.py'):
        with open('output.txt', 'w', encoding='utf-8') as f:
            f.write("Ошибка: файл user.py не найден")
        return

    # Импортируем модули
    try:
        etalon_module = importlib.import_module('etalon')
        user_module = importlib.import_module('user')
    except Exception as e:
        with open('output.txt', 'w', encoding='utf-8') as f:
            f.write(f"Ошибка при импорте модуля: {e}")
        return

    # Находим функции
    etalon_name, etalon_func = find_function(etalon_module)
    user_name, user_func = find_function(user_module)

    if etalon_func is None:
        with open('output.txt', 'w', encoding='utf-8') as f:
            f.write("Ошибка: в эталонном модуле не найдена функция")
        return

    if user_func is None:
        with open('output.txt', 'w', encoding='utf-8') as f:
            f.write("Ошибка: в модуле пользователя не найдена функция")
        return

    # Проверка совпадения имен функций
    if etalon_name != user_name:
        with open('output.txt', 'w', encoding='utf-8') as f:
            f.write(f"Ошибка: имена функций не совпадают (эталон: {etalon_name}, пользователь: {user_name})")
        return

    # ТЕСТОВЫЕ СЛУЧАИ
    test_cases = [
        {"args": (2, 3), "expected": 5},
        {"args": (0, 0), "expected": 0},
        {"args": (-1, 5), "expected": 4},
        {"args": (10, -3), "expected": 7},
    ]

    # Выполняем тесты
    with open('output.txt', 'w', encoding='utf-8') as output:
        for test in test_cases:
            args = test.get('args', ())
            expected = test.get('expected')

            # Выполняем эталон
            try:
                etalon_result = etalon_func(*args)
            except Exception as e:
                output.write(f"Ошибка при выполнении эталонного кода: {e}")
                return

            # Выполняем код пользователя
            try:
                user_result = user_func(*args)
            except Exception as e:
                output.write(f"Ошибка при выполнении кода пользователя: {e}")
                return

            # Сравниваем результаты
            if etalon_result == user_result:
                output.write("Тест пройден\n")
            else:
                output.write("Тест не пройден\n")
                output.write(f"Ожидаемый результат: {etalon_result}\n")
                output.write(f"Результат пользователя: {user_result}\n")
                return  # Останавливаемся при первой ошибке


# ============================================
# ЗАПУСК ВСЕЙ СИСТЕМЫ
# ============================================

# 1. Запускаем тесты
run_tests()

# 2. Сравниваем результаты
try:
    with open('output.txt', 'r', encoding='utf-8') as file1:
        res1 = file1.read()

    with open('res_cor.txt', 'r', encoding='utf-8') as file2:
        res2 = file2.read()

    # 3. Проверяем совпадение
    if res1 == res2:
        print('✅ Поздравляем, Вы справились!')
        print('\nРезультат выполнения:')
        print(res1)
    else:
        print('❌ Ответы не совпадают')
        print('\n--- ВАШ РЕЗУЛЬТАТ (output.txt) ---')
        print(res1)
        print('--- ОЖИДАЕМЫЙ РЕЗУЛЬТАТ (res_cor.txt) ---')
        print(res2)

except FileNotFoundError as e:
    print(f'❌ Ошибка: файл не найден - {e}')
except Exception as e:
    print(f'❌ Произошла ошибка: {e}')