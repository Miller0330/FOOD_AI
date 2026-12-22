"""
個人化每日建議量（程式計算）的測試：公式、邊界、資料不足的處理，以及提示詞是否帶入程式算好的數字。
執行方式（在 repo 根目錄）：  python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, 'Riscv2025_Server_scale_Code')
if APP not in sys.path:
    sys.path.insert(0, APP)

import personal_targets as pt  # noqa: E402

MALE = {'age': 30, 'sex': 'male', 'height_cm': 175.0, 'weight_kg': 70.0, 'activity': 'light', 'goal': 'maintain'}
FEMALE_SMALL = {'age': 20, 'sex': 'female', 'height_cm': 158.0, 'weight_kg': 44.0, 'activity': 'low', 'goal': 'lose'}


class Bmi(unittest.TestCase):
    def test_label_boundaries(self):
        cases = [(18.4, '過輕'), (18.5, '正常'), (23.9, '正常'), (24.0, '過重'), (26.9, '過重'),
                 (27.0, '輕度肥胖'), (29.9, '輕度肥胖'), (30.0, '中度肥胖'), (34.9, '中度肥胖'), (35.0, '重度肥胖')]
        for bmi, label in cases:
            with self.subTest(bmi=bmi):
                self.assertEqual(pt.bmi_label(bmi), label)


class Formula(unittest.TestCase):
    def test_known_values_for_a_man(self):
        d = pt.compute(MALE)
        self.assertEqual(d['bmi'], 22.9)
        self.assertEqual(d['bmi_label'], '正常')
        self.assertEqual(d['bmr'], 1649)           # 10*70 + 6.25*175 - 5*30 + 5 = 1648.75
        self.assertEqual(d['tdee'], 2267)          # × 1.375
        t = d['targets']
        self.assertEqual((t['calories'], t['protein'], t['fat']), (2270, 77, 76))   # 蛋白質 1.1 g/kg，脂肪占 30%
        self.assertEqual(d['missing'], [])

    def test_half_is_rounded_up(self):
        self.assertEqual(pt.compute(FEMALE_SMALL)['bmr'], 1167)       # 440 + 987.5 - 100 - 161 = 1166.5

    def test_female_formula_differs_from_male_by_166_kcal(self):
        male = pt.compute({**MALE, 'activity': 'low'})['bmr']
        female = pt.compute({**MALE, 'activity': 'low', 'sex': 'female'})['bmr']
        self.assertEqual(round(male - female), 166)

    def test_macros_add_up_to_calories(self):
        for profile in (MALE, FEMALE_SMALL, {**MALE, 'goal': 'gain', 'weight_kg': 98.0}):
            with self.subTest(profile=profile):
                t = pt.compute(profile)['targets']
                energy = t['protein'] * 4 + t['carbs'] * 4 + t['fat'] * 9
                self.assertLess(abs(energy - t['calories']), 12)           # 四捨五入造成的誤差

    def test_goal_adjusts_calories_and_protein(self):
        maintain = pt.compute({**MALE, 'goal': 'maintain'})['targets']
        gain = pt.compute({**MALE, 'goal': 'gain'})['targets']
        lose = pt.compute({**MALE, 'goal': 'lose'})['targets']
        self.assertEqual(gain['calories'] - maintain['calories'], 300)
        self.assertEqual(maintain['calories'] - lose['calories'], 500)
        self.assertGreater(gain['protein'], lose['protein'])
        self.assertGreater(lose['protein'], maintain['protein'])
        self.assertEqual(pt.compute({**MALE, 'goal': ''})['targets'], maintain)    # 沒填目標 = 維持

    def test_heavier_person_gets_higher_targets(self):
        light = pt.compute({**MALE, 'weight_kg': 50.0})['targets']
        heavy = pt.compute({**MALE, 'weight_kg': 100.0})['targets']
        self.assertGreater(heavy['calories'], light['calories'])
        self.assertGreater(heavy['protein'], light['protein'])

    def test_activity_raises_calories(self):
        values = [pt.compute({**MALE, 'activity': a})['targets']['calories'] for a in ('low', 'light', 'moderate', 'high')]
        self.assertEqual(values, sorted(values))
        self.assertEqual(len(set(values)), 4)

    def test_weight_loss_never_goes_below_the_safety_floor(self):
        woman = pt.compute({'age': 60, 'sex': 'female', 'height_cm': 150.0, 'weight_kg': 52.0, 'activity': 'low', 'goal': 'lose'})
        self.assertEqual(woman['bmi_label'], '正常')
        self.assertEqual(woman['targets']['calories'], 1200)       # 每日總消耗約 1196，減重算出約 696
        self.assertTrue(any('安全下限' in n for n in woman['notes']))
        man = pt.compute({'age': 70, 'sex': 'male', 'height_cm': 160.0, 'weight_kg': 58.0, 'activity': 'low', 'goal': 'lose'})
        self.assertEqual(man['bmi_label'], '正常')
        self.assertEqual(man['targets']['calories'], 1500)

    def test_underweight_person_is_never_put_on_a_weight_loss_plan(self):
        d = pt.compute(FEMALE_SMALL)               # BMI 17.6 過輕，目標卻選減重
        self.assertEqual(d['bmi_label'], '過輕')
        maintain = pt.compute({**FEMALE_SMALL, 'goal': 'maintain'})
        self.assertEqual(d['targets'], maintain['targets'])         # 改用維持體重計算
        self.assertTrue(any('過輕' in n and '不建議減重' in n for n in d['notes']))
        gain = pt.compute({**FEMALE_SMALL, 'goal': 'gain'})
        self.assertGreater(gain['targets']['calories'], d['targets']['calories'])   # 增肌不受影響
        self.assertFalse(any('過輕' in n for n in gain['notes']))
        normal = pt.compute({**FEMALE_SMALL, 'weight_kg': 55.0})    # 體重正常的人減重照舊
        self.assertLess(normal['targets']['calories'], pt.compute({**FEMALE_SMALL, 'weight_kg': 55.0, 'goal': 'maintain'})['targets']['calories'])

    def test_fiber_stays_in_range(self):
        for profile in (FEMALE_SMALL, MALE, {**MALE, 'weight_kg': 150.0, 'goal': 'gain', 'activity': 'high'}):
            with self.subTest(profile=profile):
                self.assertTrue(20 <= pt.compute(profile)['targets']['fiber'] <= 35)


class NotEnoughData(unittest.TestCase):
    def test_empty_profile_gives_no_targets(self):
        d = pt.compute({})
        self.assertIsNone(d['targets'])
        self.assertIsNone(d['bmi'])
        self.assertEqual(d['missing'], ['年齡', '性別', '身高', '體重'])

    def test_missing_fields_are_listed_and_bmi_still_works(self):
        d = pt.compute({'height_cm': 170.0, 'weight_kg': 65.0})
        self.assertEqual(d['bmi'], 22.5)
        self.assertIsNone(d['bmi_label'])           # 沒有年齡，不判斷成人分類
        self.assertIsNone(d['targets'])
        self.assertEqual(d['missing'], ['年齡', '性別'])

    def test_under_18_is_not_personalised(self):
        d = pt.compute({**MALE, 'age': 16})
        self.assertIsNone(d['targets'])
        self.assertIsNone(d['bmi_label'])
        self.assertIsNotNone(d['bmi'])
        self.assertTrue(d['notes'])

    def test_missing_activity_falls_back_with_a_note(self):
        d = pt.compute({**MALE, 'activity': ''})
        self.assertAlmostEqual(d['tdee'], d['bmr'] * 1.2, delta=1)     # 係數 1.2 = 幾乎不運動
        self.assertTrue(any('運動量' in n for n in d['notes']))


class Recommendations(unittest.TestCase):
    def test_structure_matches_the_fixed_version(self):
        targets = pt.compute(MALE)['targets']
        recs = pt.recommendations({'calories': 500, 'protein': 20, 'carbs': 60, 'fiber': 5, 'fat': 15}, targets)
        for key in ('calories', 'protein', 'carbs', 'fiber', 'fat'):
            self.assertEqual(set(recs[key]), {'consumed', 'recommended', 'remaining', 'percentage'})
            self.assertEqual(recs[key]['recommended'], targets[key])
        self.assertEqual(recs['calories']['remaining'], targets['calories'] - 500)
        self.assertEqual(recs['calories']['percentage'], round(500 / targets['calories'] * 100, 1))
        self.assertTrue(recs['personalized'])

    def test_percentage_is_capped_and_remaining_not_negative(self):
        targets = pt.compute(MALE)['targets']
        recs = pt.recommendations({'calories': targets['calories'] * 2}, targets)
        self.assertEqual(recs['calories']['percentage'], 100)
        self.assertEqual(recs['calories']['remaining'], 0)

    def test_default_targets_match_calculate_py(self):
        from Calculate import calculate_diet_recommendations
        fixed = calculate_diet_recommendations({})
        self.assertEqual({k: fixed[k]['recommended'] for k in pt.DEFAULT_TARGETS}, pt.DEFAULT_TARGETS)


class InPrompts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from platforms.windows import llm_advisor
        cls.m = llm_advisor

    def test_prompt_contains_program_computed_numbers(self):
        text = self.m.profile_text({**FEMALE_SMALL})
        self.assertIn('BMI 17.6（過輕）', text)
        self.assertIn('基礎代謝約 1167 大卡', text)
        self.assertIn('熱量 1400 大卡', text)          # 過輕：減重改以維持體重計算
        self.assertIn('不建議減重', text)               # 程式的提醒也會交給 AI
        self.assertIn('程式已算好的請直接引用', text)

    def test_prompt_without_enough_data_has_no_target_numbers(self):
        text = self.m.profile_text({'goal': 'lose', 'height_cm': 170.0, 'weight_kg': 65.0})
        self.assertIn('BMI 22.5', text)
        self.assertNotIn('每日建議量', text)
        self.assertNotIn('基礎代謝約', text)


if __name__ == '__main__':
    unittest.main()
