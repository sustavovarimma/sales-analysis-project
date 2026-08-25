# parsers.py
import asyncio
import aiohttp
from bs4 import BeautifulSoup
import json
import re
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class CianParser:
    def __init__(self):
        self.base_url = "https://www.cian.ru/cat.php"
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }

    async def parse_properties(self, district=None, property_type='квартира', rooms=None):
        """Парсинг объявлений с Циан"""
        params = {
            'engine_version': '2',
            'offer_type': 'flat' if property_type == 'квартира' else 'house',
            'region': '2',  # Москва и область
            'sort': 'creation_date_desc'
        }

        if district:
            # Маппинг районов (нужно адаптировать под Ханты-Мансийск)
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

    def parse_html(self, html):
        """Парсинг HTML страницы Циан"""
        soup = BeautifulSoup(html, 'html.parser')
        properties = []

        # Поиск карточек объявлений (селекторы нужно обновлять)
        offers = soup.find_all('div', {'data-name': 'Offer'})

        for offer in offers:
            try:
                property_data = self.extract_property_data(offer)
                if property_data:
                    properties.append(property_data)
            except Exception as e:
                logger.error(f"Error extracting property data: {str(e)}")
                continue

        return properties

    def extract_property_data(self, offer):
        """Извлечение данных из карточки объявления"""
        try:
            # Эти селекторы нужно адаптировать под текущую структуру Циан
            title_elem = offer.find('span', {'data-mark': 'OfferTitle'})
            price_elem = offer.find('span', {'data-mark': 'MainPrice'})
            address_elem = offer.find('div', {'data-name': 'Address'})

            if not all([title_elem, price_elem, address_elem]):
                return None

            # Извлечение цены
            price_text = price_elem.get_text().replace('₽', '').replace(' ', '').strip()
            price = float(re.sub(r'[^\d]', '', price_text)) if price_text else 0

            # Извлечение площади
            area_match = re.search(r'(\d+(?:,\d+)?)\s*м²', title_elem.get_text())
            area = float(area_match.group(1).replace(',', '.')) if area_match else 0

            # Извлечение комнат
            rooms_match = re.search(r'(\d+)-?к', title_elem.get_text())
            rooms = int(rooms_match.group(1)) if rooms_match else 0

            property_data = {
                'external_id': offer.get('data-id', ''),
                'source': 'cian',
                'district': self.extract_district(address_elem.get_text()),
                'property_type': 'квартира',  # определять по контексту
                'price': price,
                'area': area,
                'rooms': rooms,
                'price_per_m2': int(price / area) if area > 0 else 0,
                'address': address_elem.get_text().strip(),
                'url': offer.find('a', href=True)['href'] if offer.find('a', href=True) else '',
                'parsed_at': datetime.utcnow()
            }

            return property_data

        except Exception as e:
            logger.error(f"Error in extract_property_data: {str(e)}")
            return None

    def extract_district(self, address):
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

    async def parse_properties(self, district=None, property_type='квартира'):
        """Парсинг объявлений с Авито"""
        # Реализация аналогична CianParser
        # Для Авито нужно использовать их API или парсинг
        return []  # временно возвращаем пустой список


# Менеджер парсеров
class ParserManager:
    def __init__(self):
        self.cian_parser = CianParser()
        self.avito_parser = AvitoParser()

    async def parse_all_sources(self, filters=None):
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

    # geocoder.py
    import requests
    from typing import Optional, Tuple
    import logging

    logger = logging.getLogger(__name__)

    class Geocoder:
        def __init__(self):
            self.yandex_geocoder_url = "https://geocode-maps.yandex.ru/1.x/"
            self.api_key = os.getenv('YANDEX_GEOCODER_API_KEY', '')

        def geocode_address(self, address: str) -> Optional[Tuple[float, float]]:
            """Геокодирование адреса с помощью Yandex Geocoder API"""
            try:
                params = {
                    'apikey': self.api_key,
                    'geocode': f"Ханты-Мансийск, {address}",
                    'format': 'json',
                    'results': 1
                }

                response = requests.get(self.yandex_geocoder_url, params=params, timeout=10)

                if response.status_code == 200:
                    data = response.json()
                    features = data.get('response', {}).get('GeoObjectCollection', {}).get('featureMember', [])

                    if features:
                        coords = features[0]['GeoObject']['Point']['pos'].split()
                        longitude, latitude = float(coords[0]), float(coords[1])
                        return latitude, longitude

                return None

            except Exception as e:
                logger.error(f"Geocoding error for address {address}: {str(e)}")
                return None

        def reverse_geocode(self, lat: float, lon: float) -> Optional[str]:
            """Обратное геокодирование (координаты -> адрес)"""
            try:
                params = {
                    'apikey': self.api_key,
                    'geocode': f"{lon},{lat}",
                    'format': 'json',
                    'results': 1
                }

                response = requests.get(self.yandex_geocoder_url, params=params, timeout=10)

                if response.status_code == 200:
                    data = response.json()
                    features = data.get('response', {}).get('GeoObjectCollection', {}).get('featureMember', [])

                    if features:
                        return features[0]['GeoObject']['name']

                return None

            except Exception as e:
                logger.error(f"Reverse geocoding error: {str(e)}")
                return None

    # Обновляем RealEstateManager для использования геокодера
    class EnhancedRealEstateManager(RealEstateManager):
        def __init__(self):
            super().__init__()
            self.parser_manager = ParserManager()
            self.geocoder = Geocoder()

        async def update_properties_from_real_sources(self, filters=None):
            """Обновление данных из реальных источников"""
            logger.info("Starting property data update from real sources")

            try:
                # Получаем данные из всех источников
                properties = await self.parser_manager.parse_all_sources(filters)

                # Сохраняем в базу данных
                saved_count = 0
                for prop_data in properties:
                    if await self.save_property_to_db(prop_data):
                        saved_count += 1

                logger.info(f"Successfully saved {saved_count} properties to database")
                return saved_count

            except Exception as e:
                logger.error(f"Error updating properties: {str(e)}")
                return 0

        async def save_property_to_db(self, property_data):
            """Сохранение объекта недвижимости в БД"""
            try:
                # Геокодирование адреса если нет координат
                if not property_data.get('latitude') and property_data.get('address'):
                    coords = self.geocoder.geocode_address(property_data['address'])
                    if coords:
                        property_data['latitude'], property_data['longitude'] = coords

                # Проверяем, существует ли уже объект
                existing_property = Property.query.filter_by(
                    external_id=property_data['external_id'],
                    source=property_data['source']
                ).first()

                if existing_property:
                    # Обновляем существующий объект
                    for key, value in property_data.items():
                        if hasattr(existing_property, key):
                            setattr(existing_property, key, value)
                    existing_property.parsed_at = datetime.utcnow()
                else:
                    # Создаем новый объект
                    new_property = Property(**property_data)
                    db.session.add(new_property)

                db.session.commit()
                return True

            except Exception as e:
                logger.error(f"Error saving property to DB: {str(e)}")
                db.session.rollback()
                return False