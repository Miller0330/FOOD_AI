"""
每日飲食紀錄與個人資料的測試（SQLite 儲存層、提示詞組裝）。不需要硬體，也不需要 llama-server。
執行方式（在 repo 根目錄）：  python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
from datetime import datetime
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, 'Riscv2025_Server_scale_Code')
if APP not in sys.path:
    sys.path.insert(0, APP)

import diet_log  # noqa: E402

ITEM = {'key': 'rice', 'name': '白飯', 'category': '主食類', 'count': 1, 'weight_g': 250,
        'calories': 390, 'protein': 6.0, 'carbs': 92.0, 'fiber': 3.8, 'fat': 0.7}


class TempDbCase(unittest.TestCase):
    """每個測試用自己的暫存資料庫。"""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self._old = (diet_log.DB_PATH, diet_log._ready)
        diet_log.DB_PATH = os.path.join(self._dir.name, 'test.db')
        diet_log._ready = False

    def tearDown(self):
        diet_log.DB_PATH, diet_log._ready = self._old
        self._dir.cleanup()


class ProfileStorage(TempDbCase):
    def test_empty_profile_by_default(self):
        profile = diet_log.get_profile()
        self.assertFalse(diet_log.profile_has_data(profile))
        self.assertIsNone(profile['age'])

    def test_roundtrip_and_clean_text(self):
        saved = diet_log.save_profile({'avoid': '蝦、\n花生   牛奶', 'likes': '喜歡清淡', 'goal': 'lose',
                                       'age': '28', 'sex': 'female', 'height_cm': '160.5', 'weight_kg': '52',
                                       'activity': 'light'})
        self.assertEqual(saved['avoid'], '蝦、 花生 牛奶')          # 換行與連續空白壓成單一空格
        again = diet_log.get_profile()
        self.assertEqual((again['goal'], again['age'], again['height_cm'], again['weight_kg']), ('lose', 28, 160.5, 52.0))
        self.assertTrue(diet_log.profile_has_data(again))

    def test_blank_numbers_are_none(self):
        saved = diet_log.save_profile({'avoid': '蝦', 'age': '', 'height_cm': ' ', 'weight_kg': None})
        self.assertIsNone(saved['age'])
        self.assertIsNone(saved['height_cm'])
        self.assertIsNone(saved['weight_kg'])

    def test_invalid_values_are_rejected(self):
        for bad in ({'goal': 'fly'}, {'sex': 'robot'}, {'activity': 'extreme'}, {'age': '3'}, {'age': 'abc'},
                    {'height_cm': '10'}, {'weight_kg': '999'}, {'avoid': 'x' * 201}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    diet_log.clean_profile(bad)
        self.assertFalse(diet_log.profile_has_data(diet_log.get_profile()))   # 驗證失敗不會寫入

    def test_profile_change_invalidates_summary_signature(self):
        day = {'meals': [{'id': 1, 'totals': {k: 1.0 for k in diet_log.NUTRIENT_KEYS}}]}
        before = diet_log.signature(day)
        self.assertEqual(before, diet_log.signature(day))
        diet_log.save_profile({'goal': 'gain'})
        self.assertNotEqual(before, diet_log.signature(day))


class MealTime(TempDbCase):
    def test_change_time_moves_meal_to_another_day(self):
        meal_id = diet_log.add_meal('100', None, 0, [ITEM], eaten_at=datetime(2026, 11, 3, 12, 30))
        self.assertEqual(len(diet_log.get_day('2026-11-03')['meals']), 1)
        self.assertTrue(diet_log.set_meal_time(meal_id, datetime(2026, 11, 2, 19, 5)))
        self.assertEqual(diet_log.get_day('2026-11-03')['meals'], [])
        moved = diet_log.get_day('2026-11-02')['meals']
        self.assertEqual([m['time'] for m in moved], ['19:05'])
        self.assertEqual(moved[0]['items'][0]['name'], '白飯')

    def test_change_time_of_unknown_meal(self):
        self.assertFalse(diet_log.set_meal_time(999, datetime(2026, 11, 2, 8, 0)))

    def test_backfilled_meal_is_ordered_by_time(self):
        diet_log.add_meal('100', None, 0, [ITEM], eaten_at=datetime(2026, 11, 3, 18, 0))
        diet_log.add_meal('100', None, 0, [ITEM], eaten_at=datetime(2026, 11, 3, 8, 0))   # 事後補登較早的一餐
        self.assertEqual([m['time'] for m in diet_log.get_day('2026-11-03')['meals']], ['08:00', '18:00'])


class ProfileInPrompts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from platforms.windows import llm_advisor
        cls.m = llm_advisor

    def test_no_profile_adds_nothing(self):
        self.assertEqual(self.m.profile_text({}), '')
        self.assertEqual(self.m.profile_text({'avoid': '', 'goal': ''}), '')

    def test_profile_text_contains_filled_fields_only(self):
        text = self.m.profile_text({'avoid': '蝦、花生', 'goal': 'gain', 'age': 30, 'sex': 'male',
                                    'height_cm': 175.0, 'weight_kg': 70.5, 'activity': 'high'})
        for expected in ('蝦、花生', '絕對不要推薦', '增肌', '30 歲', '男性', '身高 175 公分', '體重 70.5 公斤', '每週高強度運動'):
            self.assertIn(expected, text)
        self.assertNotIn('飲食喜好', text)                       # 沒填的欄位不出現
        self.assertIn('不要自己計算 BMI', text)                  # 數字仍由程式負責

    def test_avoid_words_split(self):
        self.assertEqual(self.m.avoid_words({'avoid': '蝦、花生,牛奶 雞蛋；豆'}), ['蝦', '花生', '牛奶', '雞蛋', '豆'])
        self.assertEqual(self.m.avoid_words({}), [])

    def test_suggested_foods_skip_avoided_ones(self):
        args = ({'白飯': 1}, {'calories': 100, 'protein': 1, 'carbs': 20, 'fiber': 0.5, 'fat': 1},
                {k: {'percentage': 2} for k in ('calories', 'protein', 'carbs', 'fiber', 'fat')}, 0, {}, {})
        self.assertIn('水煮蛋', self.m.build_query(*args))
        filtered = self.m.build_query(*args, avoid=['蛋'])
        self.assertNotIn('水煮蛋', filtered)
        self.assertIn('雞胸肉', filtered)                         # 其他候選仍保留

    def test_chat_and_summary_prompts_include_profile(self):
        payload = {'day': '2026-11-03', 'meals': [], 'totals': {}, 'targets': {}, 'categories': []}
        with mock.patch.object(self.m, '_load_profile', return_value={'avoid': '蝦', 'goal': 'lose'}):
            system = self.m.build_chat_system(payload)
        self.assertIn('蝦', system)
        self.assertIn('減重', system)
        payload = {'day': '2026-11-03', 'meals': [{'time': '08:00', 'calories': 300, 'foods': ['白飯（150公克）']}],
                   'totals': {k: 10.0 for k in ('calories', 'protein', 'carbs', 'fiber', 'fat')},
                   'targets': {k: 100.0 for k in ('calories', 'protein', 'carbs', 'fiber', 'fat')}, 'categories': ['主食類']}
        self.assertIn('【使用者的個人資料】', self.m.build_daily_query(payload, self.m.profile_text({'avoid': '蝦'})))
        self.assertNotIn('個人資料', self.m.build_daily_query(payload, ''))


if __name__ == '__main__':
    unittest.main()
