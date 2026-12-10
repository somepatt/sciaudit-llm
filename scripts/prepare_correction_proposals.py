#!/usr/bin/env python3
"""Build AI-assisted correction proposals; never populate human submission files."""

import copy
import hashlib
import html
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper_loader import load_inputs
from src.validation import ROOT, read_jsonl, validate_record


def method(eids=None, rationale=None, reasons=(), categories=()):
    return dict(eids=eids, rationale=rationale, reasons=list(reasons), categories=list(categories))


CASES = {
    "PYATKIN2025_C01": {
        "title": "Даже сильные модели испытывают трудности с ограничениями",
        "verdict": "warranted",
        "priority": "high",
        "scope": "Output constraints в исследованных моделях и версии статьи 2025 года. «Today» относится к моменту статьи; не ко всем моделям декабря 2026 года.",
        "rationale": "Введение сообщает результаты ниже 50% для GPT-4.1 и Claude 3.7 Sonnet на IFBench. Figure 1 даёт конкретные результаты: Claude 4 Sonnet — 42.3, Qwen3-32B — 37.3, OpenAI o3 — 69.3. Эти данные поддерживают наличие трудностей с новыми проверяемыми ограничениями даже у сильных исследованных моделей. Они не означают, что каждая сильная модель имеет результат ниже 50%.",
        "questions": [
            "Проверить Figure 1 и различить утверждение «есть трудности» и более сильное «все модели ниже 50%».",
            "Сопоставить с первоначальным пользовательским insufficient: его не заменять автоматически; отдельно объяснить, какие основания считались недостаточными.",
        ],
        "alternatives": [
            {
                "verdict": "insufficient",
                "condition": "Если под strongest понимается строго определённый полный набор лучших моделей, а struggle требует заранее установленного порога, которого нет в claim.",
                "reason": "Нужно явно обосновать эту трактовку и недостаточность данных; один лишь высокий результат o3 не опровергает наличие трудностей.",
            }
        ],
        "context_eids": ["b0010", "b0023", "b0024"],
        "source_notes": [],
        "methods": {
            "llm": method(
                reasons=[
                    "Содержательная ошибка в исходном ответе не установлена. Сохраняем его вердикт, ссылки и объяснение; область действия уточняем в примечании к проверке."
                ]
            ),
            "agent": method(
                ["b0007", "b0010", "b0097", "b0023", "b0024"],
                "В контексте новых проверяемых output constraints вывод поддержан введением и Figure 1: Claude 4 Sonnet — 42.3, Qwen3-32B — 37.3 на IFBench; OpenAI o3 имеет более высокий результат 69.3, поэтому утверждать, что все сильные модели ниже 50%, нельзя. Речь об исследованных моделях на момент статьи, а не обо всех современных системах.",
                [
                    "Добавить численные результаты Figure 1 и её подпись к преимущественно авторским выводам из Abstract/Introduction/Conclusion. Это усиление доказательств, а не установленная неверность старых ссылок."
                ],
                ["evidence_strengthening", "scope_clarification"],
            ),
        },
    },
    "PYATKIN2025_C02": {
        "title": "Высокие результаты на знакомых ограничениях и слабое обобщение",
        "verdict": "warranted",
        "priority": "high",
        "scope": "Авторская эмпирическая интерпретация разрыва IFEval/IFBench на изученных моделях. Причина разрыва как механизм обучения не установлена отдельно.",
        "rationale": "IFEval содержит 25 шаблонов ограничений, IFBench — 58 новых ограничений и 300 prompts. Figure 1 показывает, например, Qwen3-8B: 86.3 на IFEval против 35.0 на IFBench; Claude 4 Sonnet: 91.3 против 42.3. Вместе с описанием unseen constraints эти результаты поддерживают слабое обобщение и авторскую интерпретацию overfitting. Это не аудит обучающих данных закрытых моделей и не доказательство единственной причины разрыва.",
        "questions": [
            "Проверить числа Figure 1 и отличие ограничений IFEval и IFBench.",
            "Решить, трактуется ли overfit как авторская интерпретация наблюдаемого поведения или как строго установленный механизм обучения.",
        ],
        "alternatives": [
            {
                "verdict": "overclaimed",
                "condition": "Если strongly overfit понимается как доказанный механизм обучения большинства моделей, а не эмпирическая интерпретация авторов.",
                "reason": "Разрыв качества на разных ограничениях сам по себе не исключает все альтернативные объяснения.",
            }
        ],
        "context_eids": ["b0009", "b0023", "b0024", "b0025", "b0027"],
        "source_notes": [],
        "methods": {
            "llm": method(
                ["b0007", "b0009", "b0010", "b0023", "b0025", "b0027", "b0097", "b0024"],
                None,
                [
                    "Добавить подпись Figure 1 для прослеживаемости условий сравнения. Смысл исходного объяснения сохраняется; оговорка о механизме overfitting вынесена в примечания."
                ],
                ["evidence_strengthening"],
            ),
            "agent": method(
                ["b0007", "b0009", "b0010", "b0025", "b0097", "b0023", "b0024", "b0027"],
                "В авторском контексте claim подтверждается разрывом IFEval/IFBench при новых ограничениях: Qwen3-8B — 86.3 против 35.0, Claude 4 Sonnet — 91.3 против 42.3 (Figure 1). Описание benchmark различает 25 шаблонов IFEval и 58 новых ограничений IFBench. Это поддерживает вывод о слабом обобщении и авторскую интерпретацию overfit; механизм обучения большинства моделей отдельно не доказан.",
                [
                    "Добавить сами данные Figure 1 и описание новых ограничений; исходный ответ ссылался в тексте на b0024, не включив его в predicted_eids. Подпись b0024 не заменяет численные данные b0023."
                ],
                ["evidence_strengthening", "citation_consistency", "scope_clarification"],
            ),
        },
    },
    "PYATKIN2025_C03": {
        "title": "RLVR улучшает instruction following: границы смысла",
        "verdict": "warranted",
        "priority": "high",
        "scope": "В контексте исходного Abstract instruction following означает precise/verifiable IF. Significantly читается как существенное численное улучшение; статистический тест здесь не установлен.",
        "rationale": "В сопоставимых строках Table 2 TÜLU-DPO имеет IFEval 81.1 и IFBench 25.5, а IF-RLVR (TÜLU-DPO) — 92.2 и 44.6. Это рост на 11.1 и 19.1 процентного пункта соответственно. Table 3 подтверждает эти строки. Улучшение относится к выполнению проверяемых ограничений; оно не гарантирует улучшения общей полезности ответа: Section 5 сообщает оценки 7.0 до RLVR и 6.4 после. В контексте Abstract предлагаем warranted; без этого контекста допустим более строгий разбор.",
        "questions": [
            "Сравнить именно TÜLU-DPO и IF-RLVR TÜLU-DPO в Tables 2/3; не выдавать строку TÜLU за ту же исходную policy.",
            "Подтвердить контекст precise IF и решить спор warranted/overclaimed.",
            "Не называть эффект статистически значимым без отдельного теста/интервалов.",
        ],
        "alternatives": [
            {
                "verdict": "overclaimed",
                "condition": "Если claim оценивается как обещание улучшения общего instruction following вне контекста Abstract либо как заявление о статистической значимости.",
                "reason": "Работа ограничена верифицируемыми constraints; качество выполнения основной задачи может снижаться; отдельный статистический тест в выбранном evidence не показан.",
            }
        ],
        "context_eids": ["b0018", "b0080", "b0091", "b0098"],
        "source_notes": [
            "Введение b0018 сообщает 82.4→92.2 и 28.9→45.9, но Tables 2/3 для TÜLU-DPO дают 81.1→92.2 и 25.5→44.6. Значения 82.4/28.9 относятся в Table 3 к отдельной строке TÜLU; не описывать их как контролируемое before/after одной policy.",
            "Table 6 указывает исходный IFBench TÜLU-DPO 25.2, тогда как Tables 2/3 — 25.5. Сохраняем это как расхождение источника, а не исправляем PDF или корпус. Для предлагаемого сравнения используем согласованные Tables 2/3.",
        ],
        "methods": {
            "llm": method(
                ["b0007", "b0014", "b0064", "b0065", "b0091", "b0098"],
                None,
                [
                    "Заменить вводные числа на сопоставимые строки Tables 2/3 и не смешивать их с Table 6.",
                    "Объяснить warranted через исходный контекст precise IF; убрать логическое противоречие между «основной тезис подтверждён» и неограниченным обобщением на всю полезность ответа.",
                ],
                ["numerical_comparison_correction", "scope_clarification"],
            ),
            "agent": method(
                ["b0007", "b0014", "b0064", "b0065", "b0091", "b0098"],
                None,
                [
                    "Предложить overclaimed→warranted при чтении в исходном Abstract: речь идёт о precise/verifiable IF. Альтернативу overclaimed оставить на явное решение участников.",
                    "Использовать сопоставимые строки Tables 2/3 вместо смешения вводных чисел и Table 6; сохранить предупреждение о снижении общего качества.",
                ],
                ["verdict_change", "numerical_comparison_correction", "scope_clarification"],
            ),
        },
    },
    "PYATKIN2025_C04": {
        "title": "Обучение комбинациям ограничений",
        "verdict": "warranted",
        "priority": "normal",
        "scope": "Исследованные варианты обучения и два benchmark. Не утверждается монотонный рост с каждым добавленным ограничением или улучшение на всех задачах.",
        "rationale": "Section 4.1 прямо описывает улучшение in-domain IFEval и out-of-domain IFBench. В Table 1 для qwen2.5 при переходе от одного к двум ограничениям IFEval растёт 71.2→79.9, IFBench — 48.9→53.1. Максимум IFBench 59.5 достигается при трёх ограничениях, максимум IFEval 85.8 — при шести; это разные режимы, а не одна пара результатов. Figure 2 относится к TÜLU-DPO, Table 1 — к qwen2.5. Числовые координаты Figure 2 в корпусе не оцифрованы.",
        "questions": [
            "Проверить Figure 2 для TÜLU-DPO и Table 1 для qwen2.5, не смешивать policies.",
            "Убедиться, что пара результатов взята при одном и том же числе constraints; не заявлять монотонность.",
        ],
        "alternatives": [],
        "context_eids": ["b0041", "b0042", "b0043", "b0049", "b0050"],
        "source_notes": [],
        "methods": {
            "llm": method(
                ["b0050", "b0041", "b0049", "b0053", "b0043"],
                None,
                [
                    "Исправить впечатление, что evidence относится только к одной policy: подпись Figure 2 указывает TÜLU-DPO, Table 1 — qwen2.5.",
                    "Уточнить, что оба benchmark — конкретные IFEval и IFBench; слово both не означает все возможные условия. Добавить сравнение 1→2 constraints в одном режиме.",
                ],
                [
                    "experimental_condition_clarification",
                    "scope_clarification",
                    "evidence_strengthening",
                ],
            ),
            "agent": method(
                ["b0050", "b0041", "b0053", "b0043"],
                None,
                [
                    "Разнести максимумы 71.2→85.8 и 48.9→59.5 по режимам 1→6 и 1→3; привести согласованную пару 1→2.",
                    "Уточнить различие policies Figure 2 и Table 1 и отсутствие требования монотонности в claim.",
                ],
                ["numerical_comparison_clarification", "experimental_condition_clarification"],
            ),
        },
    },
    "PYATKIN2025_C05": {
        "title": "GRPO против DPO при одинаковой исходной модели и prompts",
        "verdict": "warranted",
        "priority": "normal",
        "scope": "Контролируемый эксперимент Section 4.6/Table 5 с указанными стартовыми моделями; не универсальное превосходство GRPO.",
        "rationale": "Table 5: при старте SFT IFEval DPO 76.89 против GRPO 85.77, IFBench 25.2 против 28.6. При старте DPO — соответственно 79.67 против 89.65 и 29.3 против 30.6. Section 4.6 подтверждает одинаковые prompts и стартовую модель внутри каждой пары. Обе системы правильно нашли эти данные и направление сравнения.",
        "questions": [
            "Проверить соответствие столбцов after SFT / after DPO и не сравнивать разные стартовые модели."
        ],
        "alternatives": [],
        "context_eids": ["b0071", "b0074", "b0076"],
        "source_notes": [],
        "methods": {
            "llm": method(
                reasons=[
                    "Содержательных исправлений не предлагается; исходный ответ корректно связывает Table 5 и контролируемые условия."
                ]
            ),
            "agent": method(
                reasons=[
                    "Содержательных исправлений не предлагается; перестановка тех же трёх ID не является ошибкой evidence."
                ]
            ),
        },
    },
    "PYATKIN2025_C06": {
        "title": "RLVR может смещать приоритет с задачи на constraints",
        "verdict": "warranted",
        "priority": "normal",
        "scope": "Возможный эффект исследованного IF-RLVR/over-optimization, а не неизбежное поведение любой RLVR-модели.",
        "rationale": "Figure 7 показывает ответ на задачу о цветочном магазине, состоящий из повторений требуемых ключевых слов вместо решения задачи. Section 5 и Appendix E обсуждают over-prioritization constraints. Оценка выполнения исходной задачи без constraints у base policy выше: 7.0 против 6.4 после IF-RLVR. Это согласуется с осторожной формулировкой can cause.",
        "questions": [
            "Проверить Figure 7: повторения ключевых слов вместо решения.",
            "Не считать 7.0/6.4 человеческой оценкой или статистическим доказательством эффекта на всех RLVR-моделях.",
        ],
        "alternatives": [],
        "context_eids": ["b0015", "b0082", "b0083", "b0091", "b0247"],
        "source_notes": [
            "В Appendix E b0247 исходный PDF отсылает к Figure 5, хотя обсуждаемый пример расположен в Figure 7. Опечатка сохранена в корпусе; в предложении указываем фактические Figure 7 и Section 5."
        ],
        "methods": {
            "llm": method(
                reasons=[
                    "Содержательная ошибка не установлена; Figure 7 и численные оценки уже присутствуют в исходном evidence."
                ]
            ),
            "agent": method(
                ["b0015", "b0091", "b0247", "b0088", "b0082", "b0083"],
                None,
                [
                    "Добавить конкретный пример Figure 7 к общему обсуждению и оценкам. Это усиление evidence, а не обязательная ошибка исходного набора."
                ],
                ["evidence_strengthening"],
            ),
        },
    },
    "HUA2025_C01": {
        "title": "Perfect Agreement 73% по 12 шаблонам",
        "verdict": "warranted",
        "priority": "normal",
        "scope": "73% вопросов объединённого набора, не 73% правильных ответов и не доля согласных людей-разметчиков.",
        "rationale": "Table 3: Combined Perfect Agreement = 73%. Подпись определяет показатель как долю вопросов, для которых оценка правильности одинакова по всем 12 templates. Это может означать и одинаково правильные, и одинаково неправильные ответы. Обе системы верно нашли таблицу и определение.",
        "questions": [
            "Проверить строку Combined и определение Perfect Agreement; не путать с accuracy."
        ],
        "alternatives": [],
        "context_eids": ["b0049", "b0051", "b0053", "b0054"],
        "source_notes": [],
        "methods": {
            "llm": method(
                reasons=[
                    "Исправлений не предлагается: число, объединённый набор и смысл показателя найдены верно."
                ]
            ),
            "agent": method(
                reasons=[
                    "Исправлений не предлагается: достаточно Table 3 и определения; отсутствие дополнительного вводного блока не является само по себе ошибкой."
                ]
            ),
        },
    },
    "HUA2025_C02": {
        "title": "12 против >100 prompts: заявление авторов о репрезентативности",
        "verdict": "warranted",
        "priority": "normal",
        "scope": "ARC-Challenge и осторожная интерпретация авторов; не доказанная репрезентативность для всех datasets и всех prompts.",
        "rationale": "В Limitations авторы прямо сообщают близость ranking consistency и variance для 12 и более 100 prompts на ARC-Challenge и интерпретируют это как свидетельство репрезентативности. Отдельная таблица с этим сравнением не приведена в найденном evidence; поэтому поддержано именно осторожное авторское утверждение, а не независимо восстановленный количественный анализ.",
        "questions": [
            "Проверить абзац Limitations и сохранение слов «авторы считают».",
            "Если требовать самостоятельную численную проверку близости, отметить отсутствие опубликованных в этом evidence значений; не выдумывать их.",
        ],
        "alternatives": [],
        "context_eids": ["b0060"],
        "source_notes": [],
        "methods": {
            "llm": method(
                reasons=[
                    "Исправлений не предлагается: исходный ответ уже различает заявление авторов и отсутствие подробных чисел."
                ]
            ),
            "agent": method(
                reasons=[
                    "Исправлений не предлагается: исходный ответ содержит нужную оговорку. b0033/b0039 дают контекст метрик, но не отдельное численное сравнение 12 и >100 prompts."
                ]
            ),
        },
    },
    "HUA2025_C03": {
        "title": "κ = 0,8132: между промптами или между людьми?",
        "verdict": "warranted",
        "priority": "high",
        "scope": "Agreement по 12 шаблонам на основе человеческих judgments. Это не Human–Human agreement.",
        "rationale": "Table 3 действительно даёт Combined Fleiss κ = 0.8132. Её подпись явно определяет agreement по 12 prompt templates на основе человеческих оценок правильности. Межэкспертное согласие трёх людей — другой показатель: Table 4 даёт Combined Human–Human Fleiss κ = 0.9010. Поэтому warranted предлагаем только при прочтении claim как описания Table 3, без подмены объектом «люди-разметчики».",
        "questions": [
            "Сопоставить подписи Tables 3 и 4 и явно решить, что значит «человеческая проверка».",
            "В отчёте партнёра тип claim обозначен inter-annotator agreement; это обозначение противоречит трактовке Table 3 и требует исправления/явного решения, а не молчаливого переноса числа.",
        ],
        "alternatives": [
            {
                "verdict": "contradicted",
                "condition": "Если исходное намерение — коэффициент согласия между людьми-разметчиками (как указано в черновике отчёта партнёра).",
                "reason": "Для Human–Human Combined Table 4 прямо приводит 0.9010, а не 0.8132.",
            }
        ],
        "context_eids": ["b0053", "b0054", "b0162", "b0163"],
        "source_notes": [],
        "methods": {
            "llm": method(
                ["b0053", "b0054", "b0050", "b0049", "b0162", "b0163"],
                None,
                [
                    "Явно определить объект agreement: 12 templates, а не люди. Добавить Table 4 как контраст для исключения подмены метрики.",
                    "Не менять число в claim и не переименовывать исходный claim молча; альтернативный contradicted требует решения участников о смысле.",
                ],
                ["metric_interpretation_clarification", "evidence_strengthening"],
            ),
            "agent": method(
                ["b0053", "b0054", "b0050", "b0162", "b0163"],
                None,
                [
                    "Уточнить слишком расплывчатое «Fleiss κ для человеческих аннотаций»: в Table 3 согласие считается между prompts.",
                    "Добавить Human–Human 0.9010/Table 4 и оставить условную альтернативу contradicted на проверку участников.",
                ],
                ["metric_interpretation_clarification", "evidence_strengthening"],
            ),
        },
    },
    "HUA2025_C04": {
        "title": "Чувствительность оценки не доказывает нестабильность модели",
        "verdict": "warranted",
        "priority": "normal",
        "scope": "Возможность артефакта оценивания; не утверждение, что модели никогда не меняют правильность ответа.",
        "rationale": "Figure 1 показывает семантически эквивалентные ответы First World War и World War 1: эвристика принимает только второй, а LLM judge принимает оба. Разница оценки в этом примере возникает без изменения смысловой правильности. Это прямо поддерживает «не обязательно». Обсуждение и человеческие judgments дают дополнительный контекст, но не доказывают отсутствие любой нестабильности модели.",
        "questions": [
            "Проверить обе ветви Figure 1 и различить правильность по смыслу и эвристическую оценку.",
            "Не заменять осторожное «не обязательно» на «вся чувствительность является артефактом».",
        ],
        "alternatives": [],
        "context_eids": ["b0011", "b0012", "b0049", "b0054"],
        "source_notes": [
            "Численные std/range в b0013/b0039 являются значениями из прозы статьи. Предлагаем обосновывать этот качественный claim непосредственно Figure 1, без смешивания std, range и rank correlation."
        ],
        "methods": {
            "llm": method(
                [
                    "b0006",
                    "b0012",
                    "b0013",
                    "b0039",
                    "b0040",
                    "b0041",
                    "b0047",
                    "b0058",
                    "b0168",
                    "b0011",
                ],
                None,
                [
                    "Добавить сам пример Figure 1, а не только caption; пояснить механизм на двух эквивалентных ответах без лишнего смешения численных метрик. Это в основном усиление и уточнение, не доказанная ошибка вердикта."
                ],
                ["evidence_strengthening", "explanation_clarification"],
            ),
            "agent": method(
                ["b0006", "b0015", "b0047", "b0058", "b0168", "b0050", "b0051", "b0011", "b0012"],
                None,
                [
                    "Добавить конкретный исходный пример Figure 1 к преимущественно общим выводам.",
                    "Неполный retrieval сам по себе не означает, что уже найденного прямого примера недостаточно для осторожного claim.",
                ],
                ["evidence_strengthening", "explanation_clarification"],
            ),
        },
    },
    "HUA2025_C05": {
        "title": "Стабильность рейтингов: сравнить одинаковые наборы моделей",
        "verdict": "warranted",
        "priority": "high",
        "scope": "Сравнимые исследованные бенчмарки и 12 шаблонов; слово «обычно» допускает близкие результаты MATH. SimpleQA не является парным сравнением.",
        "rationale": "Table 1 и caption требуют сравнивать одинаковые наборы моделей. Для четырёх open-source моделей rho_bar эвристика→LLM judge: ARC-Challenge 0.3036→0.9187, OpenbookQA 0.4212→0.7360, GPQA Diamond 0.1542→0.5048. NarrativeQA: 0.5927→0.8662. MATH: 0.9593→0.9647, то есть близкие значения без доказательства существенного преимущества. Для SimpleQA эвристика отсутствует. Четыре явных улучшения и один близкий результат на пяти сравнимых бенчмарках поддерживают осторожное «обычно»; универсальное преимущество не заявляется.",
        "questions": [
            "Сравнить числа в скобках для ARC/OpenbookQA/GPQA, а не четыре модели эвристики с семью моделями judge.",
            "Обсудить, действительно ли MATH и отсутствие парного SimpleQA опровергают слово «обычно».",
            "Проверить ошибку retrieval агента: Table 1 не попала в его visible_bids для этого claim.",
        ],
        "alternatives": [],
        "context_eids": ["b0026", "b0033", "b0034", "b0039", "b0040", "b0041", "b0042"],
        "source_notes": [
            "Проза b0039 приводит для NarrativeQA исходную корреляцию 0.40, а Table 1 — 0.5927. Для численного сравнения используем Table 1; не объявляем расхождение ошибкой извлечения без оснований.",
            "Близкие значения MATH не доказывают статистическую эквивалентность; более высокие числа сами по себе не доказывают статистическую значимость.",
        ],
        "methods": {
            "llm": method(
                None,
                None,
                [
                    "Исправить сопоставление разного числа моделей: заменить 0.95/0.94/0.90 на сопоставимые 0.9187/0.7360/0.5048.",
                    "Сохранить warranted; объяснить, что «обычно» допускает MATH, а SimpleQA исключён из парного сравнения.",
                ],
                [
                    "mismatched_model_groups",
                    "numerical_comparison_correction",
                    "scope_clarification",
                ],
            ),
            "agent": method(
                ["b0039", "b0040", "b0041", "b0042", "b0060", "b0033", "b0034", "b0026"],
                None,
                [
                    "Предложить overclaimed→warranted: агент трактует «обычно» как требование преимущества без исключений.",
                    "Добавить пропущенную Table 1 и её caption; проверить преимущество на четырёх сравнимых бенчмарках, близкий MATH и отсутствие эвристики SimpleQA.",
                    "Для NarrativeQA брать значение из таблицы с явной оговоркой о расхождении с прозой.",
                ],
                [
                    "verdict_change",
                    "retrieval_omission",
                    "numerical_comparison_clarification",
                    "scope_clarification",
                ],
            ),
        },
    },
    "HUA2025_C06": {
        "title": "Эвристики часто завышают чувствительность",
        "verdict": "warranted",
        "priority": "normal",
        "scope": "Использованные эвристики, исследованные модели и benchmarks. Возможность MATH не опровергает «часто».",
        "rationale": "Figure 1 показывает механизм ложного различия в правильности эквивалентных ответов. Section 3.2 и Table 1 показывают снижение измеряемой чувствительности/повышение согласованности рейтингов при смысловой оценке. Дополнительная Table 5 сообщает std: Llama-2 0.1413→0.0182, Mistral 0.0389→0.0098. При этом на MATH специально разработанная эвристика даёт сопоставимые результаты. Данные поддерживают «часто» в исследованном наборе, без вывода обо всех эвристиках и всех задачах.",
        "questions": [
            "Различать std accuracy и согласованность рейтингов; это разные измерения чувствительности.",
            "Сохранить исключение MATH и не делать универсальный причинный вывод из одного сравнения методов оценки.",
        ],
        "alternatives": [],
        "context_eids": ["b0011", "b0012", "b0033", "b0034", "b0036", "b0040", "b0041", "b0164"],
        "source_notes": [
            "Для ranking consistency не смешивать разные наборы моделей Table 1; для NarrativeQA таблица и проза расходятся (0.5927 против 0.40). В предлагаемом обосновании нет необходимости воспроизводить спорное число из прозы."
        ],
        "methods": {
            "llm": method(
                [
                    "b0006",
                    "b0013",
                    "b0033",
                    "b0039",
                    "b0040",
                    "b0041",
                    "b0058",
                    "b0164",
                    "b0011",
                    "b0012",
                    "b0034",
                ],
                None,
                [
                    "Добавить конкретный механизм Figure 1 и caption Table 1; численный пример std взять из уже процитированной Table 5.",
                    "Наличие исключения MATH само по себе не делает осторожное «часто» необоснованным. Вердикт сохраняется.",
                ],
                ["evidence_strengthening", "explanation_clarification"],
            ),
            "agent": method(
                [
                    "b0006",
                    "b0013",
                    "b0036",
                    "b0039",
                    "b0040",
                    "b0041",
                    "b0056",
                    "b0058",
                    "b0011",
                    "b0012",
                    "b0033",
                    "b0034",
                    "b0164",
                ],
                None,
                [
                    "Добавить Figure 1 и исходную численную Table 5, чтобы опираться не только на общие выводы и прозу.",
                    "Не считать ограниченность retrieval или исключение MATH самостоятельным опровержением «часто». Вердикт сохраняется.",
                ],
                ["evidence_strengthening", "explanation_clarification"],
            ),
        },
    },
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)


def build():
    folder = ROOT / "data/proposals"
    paths = [
        folder / "llm_corrected_proposed.jsonl",
        folder / "agent_corrected_proposed.jsonl",
        folder / "manifest.json",
        ROOT / "reports/proposed_corrections.html",
    ]
    if any(p.exists() for p in paths):
        raise ValueError("Proposal artifacts already exist; do not overwrite review work")
    inputs, papers = load_inputs(ROOT / "data/submission/inputs.jsonl", ROOT)
    by_id = {row["instance_id"]: row for row in inputs}
    if set(by_id) != set(CASES):
        raise ValueError("Expected exactly the twelve frozen research claims")
    protected = [
        ROOT / f"data/submission/{name}.jsonl"
        for name in [
            "inputs",
            "manual",
            "llm_raw",
            "agent_raw",
            "llm_corrected",
            "agent_corrected",
            "reviews",
            "final_annotations",
        ]
    ]
    before = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    raw = {
        name: {r["instance_id"]: r for r in read_jsonl(ROOT / f"data/submission/{name}_raw.jsonl")}
        for name in ["llm", "agent"]
    }
    stamp = datetime.now(timezone.utc).isoformat()
    collections = {"llm": [], "agent": []}
    for item in inputs:
        identifier = item["instance_id"]
        case = CASES[identifier]
        paper = papers[item["article_path"]]
        blocks = {b["bid"]: b for b in paper["blocks"]}
        for name in collections:
            original = raw[name][identifier]
            validate_record(original, "prediction", paper)
            edit = case["methods"][name]
            unchanged = not edit["categories"]
            proposed = {
                "method": name + "_corrected",
                "verdict": case["verdict"],
                "supporting_eids": edit["eids"]
                if edit["eids"] is not None
                else original["predicted_eids"],
                "rationale": original["rationale_short"]
                if unchanged
                else (edit["rationale"] or case["rationale"]),
            }
            if len(set(proposed["supporting_eids"])) != len(proposed["supporting_eids"]):
                raise ValueError("Duplicate proposal evidence")
            # Validate semantic output without inventing human author/time fields.
            prediction = dict(
                original,
                verdict=proposed["verdict"],
                predicted_eids=proposed["supporting_eids"],
                rationale_short=proposed["rationale"],
            )
            validate_record(prediction, "prediction", paper)
            changed = []
            if proposed["verdict"] != original["verdict"]:
                changed.append(f"verdict: {original['verdict']} -> {proposed['verdict']}")
            if set(proposed["supporting_eids"]) != set(original["predicted_eids"]):
                added = sorted(set(proposed["supporting_eids"]) - set(original["predicted_eids"]))
                removed = sorted(set(original["predicted_eids"]) - set(proposed["supporting_eids"]))
                changed.append(f"supporting_eids: add {added}; remove {removed}")
            if proposed["rationale"] != original["rationale_short"]:
                changed.append("rationale: " + " ".join(edit["reasons"]))
            proposed["changes_from_raw"] = changed
            evidence_ids = list(dict.fromkeys(proposed["supporting_eids"] + case["context_eids"]))
            cited_in_text = set(re.findall(r"\bb\d{4}\b", proposed["rationale"]))
            if cited_in_text - set(evidence_ids):
                raise ValueError(f"Undeclared proposed rationale references: {identifier}")
            row = {
                "instance_id": identifier,
                "paper_id": item["paper_id"],
                "article_path": item["article_path"],
                "claim": copy.deepcopy(item["claim"]),
                "status": "ai_proposal_pending_human_review",
                "created_by": "Codex",
                "created_utc": stamp,
                "priority": case["priority"],
                "raw": copy.deepcopy(original),
                "proposed_annotation": proposed,
                "change_categories": edit["categories"],
                "explanation_of_changes": edit["reasons"],
                "scope_interpretation": case["scope"],
                "assistant_source_assessment": case["rationale"],
                "review_questions": case["questions"],
                "alternative_interpretations": case["alternatives"],
                "source_discrepancies_or_limits": case["source_notes"],
                "evidence_to_check": [copy.deepcopy(blocks[bid]) for bid in evidence_ids],
                "human_review": {
                    "status": "pending",
                    "annotator_id": None,
                    "reviewer_id": None,
                    "human_minutes": None,
                    "decision": None,
                },
            }
            if unchanged and changed:
                raise ValueError(f"No-change proposal modified content: {identifier}")
            collections[name].append(row)
    folder.mkdir(exist_ok=True)
    for name, rows in collections.items():
        (folder / f"{name}_corrected_proposed.jsonl").write_text(encode(rows))
    manifest = {
        "created_utc": stamp,
        "prepared_by": "Codex, AI-assisted source review",
        "status": "24 proposals only; zero human confirmations",
        "scope": "Same twelve unchanged claims; separate proposals for LLM and agent",
        "not_human_annotations": True,
        "human_minutes_fabricated": False,
        "raw_outputs_modified": False,
        "submission_files_modified": False,
        "external_model_calls": 0,
        "gold_accuracy_computed": False,
        "verification": "Local full-paper block review and direct PDF visual checks. Tables/figures on PYATKIN PDF pp.5,7,8 and HUA pp.3,5,11 visually inspected. Other cited source text read from the complete article corpus. This is a shared-context assistant proposal, not an independent human review.",
        "protected_file_sha256": before,
        "paper_sha256": {path: digest(ROOT / path) for path in papers},
        "proposal_file_sha256": {
            f"{name}_corrected_proposed.jsonl": digest(folder / f"{name}_corrected_proposed.jsonl")
            for name in collections
        },
        "summary": {
            name: {
                "claims": len(rows),
                "verdict_change_proposals": [
                    r["instance_id"]
                    for r in rows
                    if r["raw"]["verdict"] != r["proposed_annotation"]["verdict"]
                ],
                "no_content_changes": [
                    r["instance_id"]
                    for r in rows
                    if not r["proposed_annotation"]["changes_from_raw"]
                ],
            }
            for name, rows in collections.items()
        },
        "interpretation_policy": "Claims are read with their recorded source context. Alternative narrower/broader readings are left for real human adjudication. Improvement suggestions are not automatically counted as model errors.",
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    render(inputs, collections, manifest)
    after = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    if before != after:
        raise ValueError("Protected research data changed")
    print(json.dumps(manifest["summary"], ensure_ascii=False, indent=2))
    print(
        "Saved 24 pending proposals and reports/proposed_corrections.html. Human/submission files unchanged."
    )


def render(inputs, collections, manifest):
    def escape(value):
        return html.escape(str(value), quote=True)

    by_method = {name: {r["instance_id"]: r for r in rows} for name, rows in collections.items()}
    parts = [
        """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Предлагаемые исправления — 12 claims</title>
<style>
body{font:16px/1.6 system-ui,sans-serif;max-width:1120px;margin:36px auto;padding:0 20px;color:#17202a;background:#fafbfc}
h1,h2,h3{line-height:1.25}h2{margin-top:0}a{color:#174da1}table{border-collapse:collapse;width:100%;margin:16px 0;background:white}
td,th{padding:10px;text-align:left;border:1px solid #dce1e8;vertical-align:top}th{background:#eef2f7}
article{background:white;border:1px solid #dce1e8;border-radius:10px;padding:24px;margin:28px 0;scroll-margin-top:20px}
.notice{background:#fff3d1;border-left:4px solid #c08800;padding:14px 18px}.scope{color:#4b5563}.verdict{font-weight:700}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.6 ui-monospace,monospace;background:#f4f6f9;padding:14px}
summary{cursor:pointer;font-weight:600}details{margin:16px 0}li{margin:5px 0}.method{border-top:1px solid #ddd;padding-top:12px}
@media print{body{max-width:none;background:white;font-size:11px}article{break-inside:avoid}details{display:block}}
</style><h1>Предлагаемые исправления ответов LLM и агента</h1>
<p class="notice"><b>Черновик, подготовленный Codex.</b> Все 24 предложения ожидают вашей проверки по статье.
Это не самостоятельная человеческая разметка, не перекрёстная проверка и не итоговый gold.
Файлы raw, manual, corrected, reviews и final в submission не изменены. Время и имена проверяющих не заполнены.</p>
<p>Формулировки claims сохранены. Где исходный ответ корректен, предложено оставить его без изменений.
Усиление evidence и более ясное объяснение не следует автоматически считать содержательной ошибкой модели.
Перепроверка выполнена этим же ассистентом в общем контексте беседы; это не независимый рецензент.</p>
<p>Рекомендации читают claims с исходным контекстом статьи. При другом понимании объекта или области действия возможен иной вердикт;
альтернативы перечислены в соответствующих карточках. Все рекомендуемые здесь warranted условны до человеческого решения.</p>
<table><thead><tr><th>Claim</th><th>LLM: raw → предложение</th><th>Агент: raw → предложение</th><th>Приоритет</th></tr></thead><tbody>"""
    ]
    for item in inputs:
        identifier = item["instance_id"]
        a, b = by_method["llm"][identifier], by_method["agent"][identifier]
        parts.append(
            f'<tr><td><a href="#{escape(identifier)}">{escape(identifier)}</a></td><td>{escape(a["raw"]["verdict"])} → {escape(a["proposed_annotation"]["verdict"])}</td><td>{escape(b["raw"]["verdict"])} → {escape(b["proposed_annotation"]["verdict"])}</td><td>{escape(a["priority"])}</td></tr>'
        )
    parts.append("</tbody></table>")
    for item in inputs:
        identifier = item["instance_id"]
        case = CASES[identifier]
        a, b = by_method["llm"][identifier], by_method["agent"][identifier]
        parts.extend(
            [
                f'<article id="{escape(identifier)}"><h2>{escape(identifier)} — {escape(case["title"])}</h2>',
                f"<p><b>Неизменённый claim:</b> {escape(item['claim']['text'])}</p>",
                f'<p class="scope">Место: {escape(item["claim"].get("source_location", ""))}</p>',
                f'<p><b>Рекомендуемый вердикт:</b> <span class="verdict">{escape(case["verdict"])}</span>, ожидает проверки.</p>',
                f"<p><b>Трактовка и границы:</b> {escape(case['scope'])}</p>",
                f"<p><b>Обоснование предложения:</b> {escape(case['rationale'])}</p>",
            ]
        )
        for name, row in [("Обычная LLM", a), ("Агент", b)]:
            raw, proposed = row["raw"], row["proposed_annotation"]
            parts.append(
                f'<section class="method"><h3>{escape(name)}: {escape(raw["verdict"])} → {escape(proposed["verdict"])}</h3>'
            )
            parts.append(
                f"<p><b>Исходные ID:</b> {escape(', '.join(raw['predicted_eids']))}<br><b>Предлагаемые ID:</b> {escape(', '.join(proposed['supporting_eids']))}</p>"
            )
            parts.append(
                "<p><b>Причина / что оставить:</b></p><ul>"
                + "".join(f"<li>{escape(reason)}</li>" for reason in row["explanation_of_changes"])
                + "</ul>"
            )
            parts.append(f"<p><b>Предлагаемое объяснение:</b> {escape(proposed['rationale'])}</p>")
            if not proposed["changes_from_raw"]:
                parts.append(
                    "<p><b>Изменений содержимого не предлагается.</b> После реальной проверки changes_from_raw может остаться [].</p>"
                )
            parts.append(
                f"<details><summary>Исходный ответ и точный список предлагаемых изменений</summary><pre>{escape(json.dumps(raw, ensure_ascii=False, indent=2))}</pre><pre>{escape(json.dumps(proposed['changes_from_raw'], ensure_ascii=False, indent=2))}</pre></details></section>"
            )
        if case["alternatives"]:
            parts.append(
                '<p class="notice"><b>Альтернативная трактовка — решить людям:</b><br>'
                + "<br>".join(
                    f"{escape(x['verdict'])}: {escape(x['condition'])} {escape(x['reason'])}"
                    for x in case["alternatives"]
                )
                + "</p>"
            )
        if case["source_notes"]:
            parts.append(
                "<h3>Расхождения/ограничения самого источника</h3><ul>"
                + "".join(f"<li>{escape(x)}</li>" for x in case["source_notes"])
                + "</ul>"
            )
        parts.append(
            "<h3>Что проверить и подтвердить</h3><ul>"
            + "".join(f"<li>{escape(q)}</li>" for q in case["questions"])
            + "</ul>"
        )
        evidence = {block["bid"]: block for row in [a, b] for block in row["evidence_to_check"]}
        parts.append("<details><summary>Исходные блоки для проверки по PDF</summary>")
        for bid, block in sorted(evidence.items()):
            link = f"../data/sources/{item['paper_id']}.pdf#page={block.get('page', 1)}"
            parts.append(
                f'<h4>{escape(bid)} — <a href="{escape(link)}">PDF, страница {escape(block.get("page", "?"))}</a> — {escape(block.get("section", ""))}</h4><pre>{escape(block["text"])}</pre>'
            )
        parts.append(
            '</details><p class="scope">Статус: ожидает проверки. Решение, участник и фактическое время проверки ещё не записаны.</p></article>'
        )
    parts.append("""<h2>Как использовать</h2><ol>
<li>Откройте PDF и независимо проверьте предложенный вердикт, числа, смысл и набор evidence. Можно принять, изменить или отклонить любое предложение.</li>
<li>Сообщите ID claim, метод (LLM/агент), ваше решение, действительные ID доказательств и фактическое время проверки. Не восстанавливайте время вымышленными числами.</li>
<li>Только после подтверждения переносим проверенные ответы в llm_corrected.jsonl и agent_corrected.jsonl с реальными данными участника.</li>
<li>Первоначальная ручная разметка сохраняется отдельно. Эти предложения не заменяют независимую проверку вторым человеком и согласование final_annotations.</li>
<li>Изменения художественного/редакторского характера и расширение evidence учитывайте отдельно от исправленных численных ошибок и вердиктов.</li>
</ol><p>Генерации через API для подготовки этих предложений не выполнялись. Финальные метрики не считались.</p></html>""")
    (ROOT / "reports/proposed_corrections.html").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    build()
