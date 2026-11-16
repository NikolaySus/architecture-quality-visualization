"""One-page acceptance criteria with explicit empirical and project grounds."""
import json
import os
from pathlib import Path

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
BASE = json.loads((ROOT / 'data/model_acceptance_policy.json').read_text(encoding='utf-8'))
OUT = ROOT / 'output/pdf/text_embedding_model_acceptance_brief_v1_0.pdf'
font_dir = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
for name, filename in [('Brief', 'times.ttf'), ('BriefBold', 'timesbd.ttf'),
                       ('BriefItalic', 'timesi.ttf'), ('BriefBoldItalic', 'timesbi.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
pdfmetrics.registerFontFamily('Brief', normal='Brief', bold='BriefBold',
                              italic='BriefItalic', boldItalic='BriefBoldItalic')
body = ParagraphStyle('body', fontName='Brief', fontSize=13.5, leading=17,
                      textColor=colors.HexColor('#233247'), spaceAfter=8)
title = ParagraphStyle('title', parent=body, fontName='BriefBold', fontSize=20,
                       leading=24, spaceAfter=8)
meta = ParagraphStyle('meta', parent=body, fontSize=11, leading=14,
                      textColor=colors.HexColor('#63758a'), spaceAfter=10)
cell = ParagraphStyle('cell', parent=body, fontSize=14.5, leading=18, spaceAfter=0)
value = ParagraphStyle('value', parent=cell, alignment=TA_CENTER)
time_source = ParagraphStyle('time_source', parent=cell, leading=14)
explanation = ParagraphStyle('explanation', parent=body, fontSize=12.5, leading=14, spaceAfter=4)
story = []


def p(text, style=body):
    return Paragraph(text, style)


sources = {s['id']: s for s in BASE['sources']}
ndcg_url = 'https://arxiv.org/html/2401.17100v1'
map_url = 'https://doi.org/10.1145/1390334.1390347'
time_url = 'https://gwern.net/doc/economics/advertising/2004-galletta.pdf'
quality_link = '<link color="#405e7c" href="' + ndcg_url + '">Pathak et al.<br/>CHIIR 2024 [1]</link>'
map_link = '<link color="#405e7c" href="' + map_url + '">Al-Maskari et al.<br/>SIGIR 2008 [2]</link>'
time_link = '<link color="#405e7c" href="' + time_url + '">Galletta et al.<br/>JAIS 2004 [3]</link>'
story += [p('Приёмка моделей текстовых эмбеддингов', title),
          p('Проектные критерии приёмки · версия 1.0 · 03.11.2026', meta),
          p('<b>Все пять условий обязательны.</b> Качество - среднее по набору. '
            'Время - каждый запрос после прогрева, с токенизацией; пакет из одного текста, '
            'фиксированное оборудование.')]
rows = [[p('<b>Критерий</b>', cell), p('<b>Метрика</b>', cell),
         p('<b>Граница</b>', value), p('<b>Основание</b>', cell)]]
thresholds = []
for item in BASE['quality_floors']:
    is_ndcg = item['metric'] == 'nDCG@10'
    thresholds.append(0.6 if is_ndcg else 0.2)
    name = item['benchmark'].replace('RetrievalHardNegatives', 'Retrieval<br/>HardNegatives')
    rows.append([p(name + '<br/><font size="11">' + item['split'] + ' / ' + item['subset'] + '</font>', cell),
                 p(item['metric'], cell),
                 p('Не менее<br/><b>0,60</b>' if is_ndcg else 'Не менее<br/><b>0,20</b>', value), p('', cell)])
rows[1][3] = p(quality_link + '<br/><br/><font size="12">164 участника;<br/>1398 наблюдений.<br/><br/>0,60 - граница высокой категории качества.</font>', cell)
rows[4][3] = p(map_link + '<br/><font size="12">56 участников;<br/>448 поисковых сеансов.<br/>Таблица 1.</font>', time_source)
rows.append([p('Формирование<br/>одного эмбеддинга', cell), p('Время<br/>каждого<br/>запроса', cell),
             p('Строго<br/><b>менее 4 с</b>', value),
             p(time_link + '<br/><font size="12">196 участников.<br/>Рекомендация авторов: задержка сайта менее 4 с.</font>', time_source)])
assert thresholds == [0.6, 0.6, 0.6, 0.2]
t = Table(rows, colWidths=[65*mm, 34*mm, 32*mm, 43*mm], hAlign='LEFT')
t.setStyle(TableStyle([
    ('SPAN', (3,1), (3,3)), ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#c2cad3')),
    ('LEFTPADDING', (0,0), (-1,-1), 8), ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ('TOPPADDING', (0,0), (-1,-1), 6), ('BOTTOMPADDING', (0,0), (-1,-1), 6),
]))
story += [t, Spacer(1, 2*mm)]
story += [p('<b>[1] nDCG.</b> Порог 0,60 выбран по границе категории высокого '
            'качества поиска. В исследовании nDCG@10 положительно связан с '
            'удовлетворённостью (p = 0,010; §4.2, табл. 3).', explanation),
          p('<b>[2] MAP.</b> В более успешном условии геометрическое среднее AP '
            'составило 0,20 против 0,05: находили 3,37 против 2,21 релевантного '
            'документа, выполняли 3,27 против 4,09 запроса; удовлетворённость '
            'составила 2,34 против 2,04 по шкале 1-4 (p &lt; 0,01). '
            'При отсутствии различий столь же или более экстремальный результат '
            'имел бы вероятность менее 1% при допущениях теста.', explanation),
          p('<b>[3] Время.</b> Авторы рекомендуют задержку сайта менее 4 с, чтобы '
            'пользователи продолжали задачу или возвращались.', explanation)]
OUT.parent.mkdir(parents=True, exist_ok=True)
SimpleDocTemplate(str(OUT), pagesize=(210*mm,297*mm), leftMargin=18*mm,
                  rightMargin=18*mm, topMargin=15*mm, bottomMargin=18*mm,
                  title='Приёмка моделей текстовых эмбеддингов. Проектные критерии', author='').build(story)
pdf = PdfReader(OUT)
assert len(pdf.pages) == 1, len(pdf.pages)
assert {a.get_object()['/A']['/URI'] for a in pdf.pages[0].get('/Annots', [])} == {ndcg_url, map_url, time_url}
print(OUT)
assert 'MAP@1000' in pdf.pages[0].extract_text()
assert 'Для эмбеддинга это лишь' not in pdf.pages[0].extract_text()
print('Pages: 1; nDCG >= 0.60; MAP >= 0.20; each measured latency < 4 s')
