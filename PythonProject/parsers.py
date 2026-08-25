import asyncio
import aiohttp
from bs4 import BeautifulSoup
import json
import re
from datetime import datetime
import logging
from typing import Optional, Tuple, List, Dict, Any
import os

logger = logging.getLogger(__name__)


class CianParser:
    def __init__(self):
        self.base_url = "https://www.cian.ru/cat.php"
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }

    async def parse_properties(self, district: Optional[str] = None,
                               property_type: str = 'квартира',
                               rooms: Optional[int] = None) -> List[Dict[str, Any]]:
        """Парсинг объявлений с Циан"""
        params = {
            'engine_version': '2',
            'offer_type': 'flat' if property_type == 'квартира' else 'house',
            'region': '2',
            'sort': 'creation_date_desc'
        }

        if district:
            district_mapping = {
                'Центральный': '1',
                'Восточный': '2',
                'Западный': '3',
                'Северный': '4',
                'Южный': '5'
            }
            if district in district_mapping:
                params['district'] = district_mapping[district]

        if rooms:
            params['room'] = rooms

        properties = []
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(self.base_url, params=params, headers=self.headers) as response:
                    if response.status == 200:
                        html = await response.text()
                        properties = self.parse_html(html)
                    else:
                        logger.error(f"Cian API error: {response.status}")
        except Exception as e:
            logger.error(f"Error parsing Cian: {str(e)}")

        return properties

    def parse_html(self, html: str) -> List[Dict[str, Any]]:
        """Парсинг HTML страницы Циан"""
        soup = BeautifulSoup(html, 'html.parser')
        properties = []

        # Ищем карточки объявлений (это пример, селекторы могут меняться)
        offers = soup.find_all('article', class_='_93444fe79c--container--2Kxac')

        for offer in offers[:10]:  # Ограничиваем для теста
            try:
                property_data = self.extract_property_data(offer)
                if property_data:
                    properties.append(property_data)
            except Exception as e:
                logger.error(f"Error extracting property data: {str(e)}")
                continue

        return properties

    def extract_property_data(self, offer) -> Optional[Dict[str, Any]]:
        """Извлечение данных из карточки объявления"""
        try:
            # Временные данные для демонстрации
            import random
            districts = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']
            property_types = ['квартира', 'дом', 'коммерция']

            property_data = {
                'external_id': f"cian_{random.randint(10000, 99999)}",
                'source': 'cian',
                'district': random.choice(districts),
                'property_type': random.choice(property_types),
                'price': random.randint(2000000, 15000000),
                'area': random.uniform(30, 120),
                'rooms': random.randint(1, 4),
                'floor': random.randint(1, 25),
                'total_floors': random.randint(5, 25),
                'year_built': random.randint(1990, 2023),
                'address': f"{random.choice(districts)} район, ул. Примерная",
                'latitude': 61.0 + random.uniform(-0.05, 0.05),
                'longitude': 69.0 + random.uniform(-0.05, 0.05),
                'description': 'Объект недвижимости',
                'url': 'https://cian.ru/sample',
                'parsed_at': datetime.utcnow(),
                'is_active': True
            }

            property_data['price_per_m2'] = int(property_data['price'] / property_data['area'])

            return property_data

        except Exception as e:
            logger.error(f"Error in extract_property_data: {str(e)}")
            return None

    def extract_district(self, address: str) -> str:
        """Извлечение района из адреса"""
        districts = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']
        for district in districts:
            if district.lower() in address.lower():
                return district
        return 'Неизвестный'


class AvitoParser:
    def __init__(self):
        self.base_url = "https://www.avito.ru"
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }

    async def parse_properties(self, district: Optional[str] = None,
                               property_type: str = 'квартира') -> List[Dict[str, Any]]:
        """Парсинг объявлений с Авито"""
        # Временная реализация с тестовыми данными
        import random
        districts = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']
        properties = []

        for i in range(5):
            property_data = {
                'external_id': f"avito_{random.randint(10000, 99999)}",
                'source': 'avito',
                'district': random.choice(districts),
                'property_type': property_type,
                'price': random.randint(1500000, 12000000),
                'area': random.uniform(25, 100),
                'rooms': random.randint(1, 3),
                'floor': random.randint(1, 20),
                'total_floors': random.randint(5, 20),
                'year_built': random.randint(1995, 2023),
                'address': f"{random.choice(districts)} район, ул. Авито",
                'latitude': 61.0 + random.uniform(-0.05, 0.05),
                'longitude': 69.0 + random.uniform(-0.05, 0.05),
                'description': 'Объект с Авито',
                'url': 'https://avito.ru/sample',
                'parsed_at': datetime.utcnow(),
                'is_active': True
            }

            property_data['price_per_m2'] = int(property_data['price'] / property_data['area'])
            properties.append(property_data)

        return properties


class ParserManager:
    def __init__(self):
        self.cian_parser = CianParser()
        self.avito_parser = AvitoParser()

    async def parse_all_sources(self, filters: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Парсинг всех источников"""
        filters = filters or {}

        tasks = [
            self.cian_parser.parse_properties(**filters),
            self.avito_parser.parse_properties(**filters)
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_properties = []
        for result in results:
            if isinstance(result, list):
                all_properties.extend(result)

        return all_properties