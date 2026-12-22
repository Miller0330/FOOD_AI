"""
依個人資料估算每日建議量（程式計算，不經過 LLM）。與平台、模型無關；只有 Windows 平台使用。

流程：BMI → 基礎代謝（Mifflin-St Jeor 公式）→ 每日總消耗（乘上運動量係數）→ 依目標調整熱量 →
蛋白質（每公斤體重）、脂肪（占熱量 30%）、碳水（其餘熱量）、膳食纖維。
結果是一般健康成人的粗略估算，不是醫療建議；未滿 18 歲、懷孕、疾病等情況不適用。
資料不夠（缺性別、年齡、身高或體重）或未滿 18 歲時不產生個人化建議量，系統繼續用固定的一般成人值。
"""

import math

# 與 Calculate.py 的固定值一致：沒有個人化結果時使用
DEFAULT_TARGETS = {'calories': 2000, 'protein': 60, 'carbs': 300, 'fiber': 25, 'fat': 65}

ACTIVITY_FACTOR = {'low': 1.2, 'light': 1.375, 'moderate': 1.55, 'high': 1.725}
GOAL_KCAL_DELTA = {'gain': 300, 'lose': -500, 'maintain': 0, '': 0}
PROTEIN_G_PER_KG = {'gain': 1.6, 'lose': 1.3, 'maintain': 1.1, '': 1.1}
MIN_KCAL = {'female': 1200, 'male': 1500}     # 減重時熱量的安全下限
MAX_KCAL = 4500
FAT_SHARE = 0.30                               # 脂肪占熱量的比例
MIN_ADULT_AGE = 18


def _round(x):
    """一般的四捨五入（Python 內建 round 是四捨六入五成雙，1166.5 會變成 1166，顯示給使用者不直觀）。"""
    return int(math.floor(x + 0.5))


def bmi_label(bmi):
    """成人 BMI 分類（臺灣衛福部國健署標準）。"""
    if bmi < 18.5:
        return '過輕'
    if bmi < 24:
        return '正常'
    if bmi < 27:
        return '過重'
    if bmi < 30:
        return '輕度肥胖'
    if bmi < 35:
        return '中度肥胖'
    return '重度肥胖'


def compute(profile):
    """
    回傳 {'bmi', 'bmi_label', 'bmr', 'tdee', 'targets', 'missing', 'notes'}。
    算不出來的項目是 None；targets 有值才代表可以用個人化建議量。
    """
    profile = profile or {}
    age, sex = profile.get('age'), profile.get('sex')
    height, weight = profile.get('height_cm'), profile.get('weight_kg')
    goal, activity = profile.get('goal') or '', profile.get('activity') or ''
    out = {'bmi': None, 'bmi_label': None, 'bmr': None, 'tdee': None, 'targets': None, 'missing': [], 'notes': []}

    adult = age is not None and age >= MIN_ADULT_AGE
    if height and weight:
        out['bmi'] = round(weight / (height / 100) ** 2, 1)
        if adult:
            out['bmi_label'] = bmi_label(out['bmi'])

    if age is not None and age < MIN_ADULT_AGE:
        out['notes'].append(f'未滿 {MIN_ADULT_AGE} 歲，成人公式不適用，每日建議量維持一般成人的預設值')
        return out
    out['missing'] = [name for name, value in (('年齡', age), ('性別', sex), ('身高', height), ('體重', weight)) if not value]
    if out['missing']:
        return out

    bmr = 10 * weight + 6.25 * height - 5 * age + (5 if sex == 'male' else -161)
    factor = ACTIVITY_FACTOR.get(activity)
    if factor is None:
        factor = ACTIVITY_FACTOR['low']
        out['notes'].append('沒填運動量，以「幾乎不運動」估算')
    tdee = bmr * factor

    if goal == 'lose' and out['bmi_label'] == '過輕':      # 過輕的人不該再減重：改用維持體重計算
        goal = 'maintain'
        out['notes'].append('BMI 屬於過輕，不建議減重，已改以維持體重計算建議量；想調整體重請諮詢醫師或營養師')

    calories = tdee + GOAL_KCAL_DELTA.get(goal, 0)
    floor = MIN_KCAL[sex]
    if calories < floor:
        calories = floor
        out['notes'].append(f'依目標算出的熱量低於安全下限，已設為 {floor} 大卡')
    calories = _round(min(calories, MAX_KCAL) / 10) * 10

    protein = _round(weight * PROTEIN_G_PER_KG.get(goal, 1.1))
    fat = _round(calories * FAT_SHARE / 9)
    carbs = max(0, _round((calories - protein * 4 - fat * 9) / 4))
    fiber = _round(min(max(14 * calories / 1000, 20), 35))

    out.update(bmr=_round(bmr), tdee=_round(tdee),
               targets={'calories': calories, 'protein': protein, 'carbs': carbs, 'fiber': fiber, 'fat': fat})
    return out


def recommendations(total, targets):
    """與 Calculate.calculate_diet_recommendations 相同的結構，但用個人化的建議量。"""
    recs = {}
    for key, recommended in targets.items():
        consumed = total.get(key, 0)
        recs[key] = {
            'consumed': consumed,
            'recommended': recommended,
            'remaining': max(0, recommended - consumed),
            'percentage': min(100, round(consumed / recommended * 100, 1)) if recommended > 0 else 0,
        }
    recs['advice'] = []            # 頁面沒有使用這個欄位；保留是為了與固定版的結構一致
    recs['personalized'] = True
    return recs
