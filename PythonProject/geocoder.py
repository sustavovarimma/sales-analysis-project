import requests
from typing import Optional, Tuple
import logging
import os

logger = logging.getLogger(__name__)


class Geocoder:
    def __init__(self):
        self.yandex_geocoder_url = "https://geocode-maps.yandex.ru/1.x/"
        self.api_key = os.getenv('YANDEX_GEOCODER_API_KEY', 'demo-key')

    def geocode_address(self, address: str) -> Optional[Tuple[float, float]]:
        """Геокодирование адреса с помощью Yandex Geocoder API"""
        try:
            # Для демонстрации возвращаем координаты Ханты-Мансийска
            if 'Центральный' in address:
                return 61.003, 69.018
            elif 'Восточный' in address:
                return 61.005, 69.025
            elif 'Западный' in address:
                return 61.001, 69.010
            elif 'Северный' in address:
                return 61.008, 69.015
            elif 'Южный' in address:
                return 61.002, 69.020
            else:
                return 61.004, 69.017  # Центр города

        except Exception as e:
            logger.error(f"Geocoding error for address {address}: {str(e)}")
            return None

    def reverse_geocode(self, lat: float, lon: float) -> Optional[str]:
        """Обратное геокодирование (координаты -> адрес)"""
        try:
            # Демо-реализация
            districts = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']
            import random
            return f"Ханты-Мансийск, {random.choice(districts)} район"

        except Exception as e:
            logger.error(f"Reverse geocoding error: {str(e)}")
            return None