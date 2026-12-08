"""
Generative AI in Education — AI-диагностика Python-кода в стиле контест-платформы.

Запуск:  uvicorn main:app --reload
Открыть: http://127.0.0.1:8000
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
RAW_PRIMARY = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5").strip()

# Каскадный список моделей (от мощных к быстрым)
AVAILABLE_MODELS = [
    "claude-sonnet-5-5",
    "claude-sonnet-4-6",
    "claude-haiku-5-5",
    "claude-haiku-4-5-20251001",
    "claude-opus-5-5",
]
PRIMARY_MODEL = RAW_PRIMARY if RAW_PRIMARY in AVAILABLE_MODELS else "claude-sonnet-5-5"
FALLBACK_MODELS: List[str] = list(dict.fromkeys([PRIMARY_MODEL] + AVAILABLE_MODELS))

MAX_TOKENS = int(os.getenv("ANTHROPIC_MAX_TOKENS", "8000"))
REQUEST_TIMEOUT = float(os.getenv("ANTHROPIC_TIMEOUT", "120"))
MAX_ATTEMPTS = 2

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("genai-edu")

client: Optional[anthropic.AsyncAnthropic] = (
    anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY, timeout=REQUEST_TIMEOUT, max_retries=1)
    if ANTHROPIC_API_KEY
    else None
)

app = FastAPI(title="Generative AI in Education — Python Diagnostics", version="1.0.0")

Lang = Literal["kz", "ru", "en"]

# --------------------------------------------------------------------------- #
# Preloaded contest tasks (A–E). Every starter code contains a deliberate bug.
# --------------------------------------------------------------------------- #
TASKS: List[Dict[str, Any]] = [
    {
        "id": "A",
        "points": 3,
        "difficulty": "medium",
        "time_limit": 1,
        "title": {
            "ru": "Первый из длиннейших подъёмов",
            "kz": "Ең ұзын өсулердің біріншісі",
            "en": "First of the Longest Rises",
        },
        "topic": {"ru": "Циклы и массивы", "kz": "Циклдар мен массивтер", "en": "Loops & arrays"},
        "statement": {
            "ru": "Подъёмом называется непрерывный участок массива, в котором каждый следующий элемент строго больше предыдущего. Дан массив из n целых чисел. Найдите самый длинный подъём; если таких несколько — выберите первый (с наименьшим номером начала). Выведите номер его первого элемента (нумерация с 1) и его длину.",
            "kz": "Өсу деп массивтің әрбір келесі элементі алдыңғысынан қатаң үлкен болатын үздіксіз бөлігін айтамыз. n бүтін саннан тұратын массив берілген. Ең ұзын өсуді табыңыз; егер ондай бірнешеу болса — біріншісін (басталу нөмірі ең кіші) таңдаңыз. Оның бірінші элементінің нөмірін (1-ден бастап нөмірлеу) және ұзындығын шығарыңыз.",
            "en": "A rise is a contiguous segment of an array where every next element is strictly greater than the previous one. Given an array of n integers, find the longest rise; if there are several, choose the first one (smallest starting index). Print the index of its first element (1-based) and its length.",
        },
        "input_format": {
            "ru": "В первой строке — число n (1 ≤ n ≤ 10⁵). Во второй строке — n целых чисел через пробел.",
            "kz": "Бірінші жолда — n саны (1 ≤ n ≤ 10⁵). Екінші жолда — бос орынмен бөлінген n бүтін сан.",
            "en": "The first line contains n (1 ≤ n ≤ 10⁵). The second line contains n space-separated integers.",
        },
        "output_format": {
            "ru": "Два числа: номер начала первого из длиннейших подъёмов и его длина.",
            "kz": "Екі сан: ең ұзын өсулердің біріншісінің басталу нөмірі және оның ұзындығы.",
            "en": "Two numbers: the starting index of the first longest rise and its length.",
        },
        "samples": [{"input": "8\n1 2 3 1 2 3 4 0", "output": "4 4"}],
        "starter_code": (
            "n = int(input())\n"
            "a = list(map(int, input().split()))\n"
            "best_len = 1\n"
            "best_start = 0\n"
            "cur_len = 1\n"
            "cur_start = 0\n"
            "for i in range(1, n - 1):\n"
            "    if a[i] > a[i - 1]:\n"
            "        cur_len += 1\n"
            "    else:\n"
            "        cur_len = 1\n"
            "        cur_start = i\n"
            "    if cur_len > best_len:\n"
            "        best_len = cur_len\n"
            "        best_start = cur_start\n"
            "print(best_start + 1, best_len)\n"
        ),
    },
    {
        "id": "B",
        "points": 2,
        "difficulty": "easy",
        "time_limit": 1,
        "title": {"ru": "Сумма цифр числа", "kz": "Санның цифрларының қосындысы", "en": "Sum of Digits"},
        "topic": {"ru": "Цикл while", "kz": "while циклі", "en": "While loops"},
        "statement": {
            "ru": "Дано неотрицательное целое число n. Найдите сумму его цифр.",
            "kz": "Теріс емес бүтін n саны берілген. Оның цифрларының қосындысын табыңыз.",
            "en": "Given a non-negative integer n, find the sum of its digits.",
        },
        "input_format": {
            "ru": "Одно целое число n (0 ≤ n ≤ 10¹⁸).",
            "kz": "Бір бүтін сан n (0 ≤ n ≤ 10¹⁸).",
            "en": "A single integer n (0 ≤ n ≤ 10¹⁸).",
        },
        "output_format": {
            "ru": "Одно целое число — сумма цифр числа n.",
            "kz": "Бір бүтін сан — n санының цифрларының қосындысы.",
            "en": "A single integer — the sum of the digits of n.",
        },
        "samples": [{"input": "12345", "output": "15"}],
        "starter_code": (
            "n = int(input())\n"
            "total = 0\n"
            "while n > 0:\n"
            "    total += n % 10\n"
            "    n = n / 10\n"
            "print(total)\n"
        ),
    },
    {
        "id": "C",
        "points": 3,
        "difficulty": "medium",
        "time_limit": 1,
        "title": {"ru": "Фильтрация чётных элементов", "kz": "Жұп элементтерді сүзу", "en": "Filtering Even Elements"},
        "topic": {"ru": "Списки", "kz": "Тізімдер", "en": "Lists"},
        "statement": {
            "ru": "Дан список из n целых чисел. Удалите из него все нечётные числа, сохранив порядок оставшихся элементов, и выведите получившийся список. Гарантируется, что хотя бы одно чётное число есть.",
            "kz": "n бүтін саннан тұратын тізім берілген. Одан барлық тақ сандарды өшіріп, қалған элементтердің ретін сақтай отырып, шыққан тізімді шығарыңыз. Кемінде бір жұп сан бар екені кепілдендіріледі.",
            "en": "Given a list of n integers, remove all odd numbers while keeping the order of the remaining elements, and print the resulting list. At least one even number is guaranteed.",
        },
        "input_format": {
            "ru": "В первой строке — число n (1 ≤ n ≤ 10⁵). Во второй строке — n целых чисел через пробел.",
            "kz": "Бірінші жолда — n саны (1 ≤ n ≤ 10⁵). Екінші жолда — бос орынмен бөлінген n бүтін сан.",
            "en": "The first line contains n (1 ≤ n ≤ 10⁵). The second line contains n space-separated integers.",
        },
        "output_format": {
            "ru": "Чётные числа исходного списка через пробел.",
            "kz": "Бастапқы тізімдегі жұп сандар, бос орынмен бөлінген.",
            "en": "The even numbers of the original list, space-separated.",
        },
        "samples": [{"input": "6\n1 3 2 5 7 4", "output": "2 4"}],
        "starter_code": (
            "n = int(input())\n"
            "a = list(map(int, input().split()))\n"
            "for x in a:\n"
            "    if x % 2 != 0:\n"
            "        a.remove(x)\n"
            "print(*a)\n"
        ),
    },
    {
        "id": "D",
        "points": 3,
        "difficulty": "medium",
        "time_limit": 1,
        "title": {"ru": "Подсчёт уникальных символов", "kz": "Бірегей символдарды санау", "en": "Counting Unique Characters"},
        "topic": {"ru": "Строки и словари", "kz": "Жолдар мен сөздіктер", "en": "Strings & dictionaries"},
        "statement": {
            "ru": "Дана строка s. Посчитайте, сколько различных символов встречается в ней ровно один раз. Регистр букв не учитывается (A и a — один и тот же символ), пробелы не считаются. Строка может быть пустой — тогда ответ 0.",
            "kz": "s жолы берілген. Онда дәл бір рет кездесетін әртүрлі символдардың санын табыңыз. Әріп регистрі ескерілмейді (A мен a — бір символ), бос орындар есептелмейді. Жол бос болуы мүмкін — онда жауап 0.",
            "en": "Given a string s, count how many distinct characters occur in it exactly once. Letter case is ignored (A and a are the same character) and spaces are not counted. The string may be empty — then the answer is 0.",
        },
        "input_format": {
            "ru": "Одна строка s (длина от 0 до 10⁵).",
            "kz": "Бір жол s (ұзындығы 0-ден 10⁵-ке дейін).",
            "en": "A single line s (length from 0 to 10⁵).",
        },
        "output_format": {
            "ru": "Одно целое число — ответ.",
            "kz": "Бір бүтін сан — жауап.",
            "en": "A single integer — the answer.",
        },
        "samples": [{"input": "Hello World", "output": "5"}],
        "starter_code": (
            "s = input()\n"
            "counts = {}\n"
            "for ch in s:\n"
            "    if ch in counts:\n"
            "        counts[ch] += 1\n"
            "    else:\n"
            "        counts[ch] = 1\n"
            "unique = 0\n"
            "for ch in counts:\n"
            "    if counts[ch] == 1:\n"
            "        unique += 1\n"
            "print(unique)\n"
        ),
    },
    {
        "id": "E",
        "points": 2,
        "difficulty": "easy",
        "time_limit": 1,
        "title": {"ru": "Рекурсивный факториал", "kz": "Рекурсивті факториал", "en": "Recursive Factorial"},
        "topic": {"ru": "Рекурсия", "kz": "Рекурсия", "en": "Recursion"},
        "statement": {
            "ru": "Дано целое число n (0 ≤ n ≤ 20). Вычислите n! с помощью рекурсивной функции. Напомним, что 0! = 1.",
            "kz": "Бүтін n саны берілген (0 ≤ n ≤ 20). Рекурсивті функция арқылы n! мәнін есептеңіз. Еске салайық: 0! = 1.",
            "en": "Given an integer n (0 ≤ n ≤ 20), compute n! using a recursive function. Recall that 0! = 1.",
        },
        "input_format": {
            "ru": "Одно целое число n.",
            "kz": "Бір бүтін сан n.",
            "en": "A single integer n.",
        },
        "output_format": {
            "ru": "Значение n!.",
            "kz": "n! мәні.",
            "en": "The value of n!.",
        },
        "samples": [{"input": "5", "output": "120"}],
        "starter_code": (
            "def factorial(n):\n"
            "    return n * factorial(n - 1)\n"
            "\n"
            "n = int(input())\n"
            "print(factorial(n))\n"
        ),
    },
]
TASKS_BY_ID = {t["id"]: t for t in TASKS}

# --------------------------------------------------------------------------- #
# Pydantic models — request & validated AI response
# --------------------------------------------------------------------------- #
class DiagnoseRequest(BaseModel):
    code: str = Field(..., min_length=1, max_length=20000)
    task_id: Optional[str] = Field(default=None, max_length=10)
    language: Lang = "ru"
    custom_statement: Optional[str] = Field(default=None, max_length=4000)


def _to_text(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, dict):
        return ", ".join(f"{k} = {val}" for k, val in v.items())
    if isinstance(v, list):
        return ", ".join(str(x) for x in v)
    return str(v)


def _to_opt_int(v: Any) -> Optional[int]:
    if v in (None, "", "null", "None"):
        return None
    try:
        n = int(float(v))
    except (TypeError, ValueError):
        m = re.search(r"\d+", str(v))
        return int(m.group()) if m else None
    return n if n > 0 else None


class TraceStep(BaseModel):
    step: int
    line: Optional[int] = None
    variables: str = ""
    condition: str = ""
    action: str = ""

    @field_validator("variables", "condition", "action", mode="before")
    @classmethod
    def coerce_text(cls, v: Any) -> str:
        return _to_text(v)

    @field_validator("line", mode="before")
    @classmethod
    def coerce_line(cls, v: Any) -> Optional[int]:
        return _to_opt_int(v)


ERROR_TYPE_ALIASES = {
    "logic": "logic", "logical": "logic", "logic_error": "logic", "runtime": "logic", "runtime_error": "logic",
    "syntax": "syntax", "syntax_error": "syntax",
    "edge_case": "edge_case", "edge": "edge_case", "boundary": "edge_case", "edgecase": "edge_case",
    "optimal": "optimal", "correct": "optimal", "ok": "optimal", "none": "optimal",
}


class Diagnosis(BaseModel):
    error_type: Literal["logic", "syntax", "edge_case", "optimal"]
    line: Optional[int] = None
    title: str
    explanation: str
    socratic_question: str
    hint: str = ""
    fixed_code: str = ""

    @field_validator("error_type", mode="before")
    @classmethod
    def norm_type(cls, v: Any) -> str:
        key = str(v or "").strip().lower().replace(" ", "_").replace("-", "_")
        return ERROR_TYPE_ALIASES.get(key, "logic")

    @field_validator("line", mode="before")
    @classmethod
    def coerce_line(cls, v: Any) -> Optional[int]:
        return _to_opt_int(v)


BLANK_RE = re.compile(r"\[\[(\d+)\]\]")


class FillBlanks(BaseModel):
    instruction: str
    code: str
    answers: List[List[str]]
    explanation: str = ""

    @field_validator("answers", mode="before")
    @classmethod
    def norm_answers(cls, v: Any) -> List[List[str]]:
        out: List[List[str]] = []
        for item in v or []:
            if isinstance(item, (list, tuple)):
                out.append([str(x) for x in item if str(x).strip()])
            else:
                out.append([str(item)])
        return out

    @model_validator(mode="after")
    def check_blanks(self) -> "FillBlanks":
        markers = sorted({int(m) for m in BLANK_RE.findall(self.code)})
        if not markers:
            raise ValueError("fill_blanks.code must contain [[1]]-style blanks")
        if len(self.answers) < len(markers):
            raise ValueError("fill_blanks.answers has fewer entries than blanks in code")
        mapping = {old: i + 1 for i, old in enumerate(markers)}
        self.code = BLANK_RE.sub(lambda m: f"[[{mapping[int(m.group(1))]}]]", self.code)
        self.answers = [a or [""] for a in self.answers[: len(markers)]]
        return self


class BugHunt(BaseModel):
    instruction: str
    lines: List[str] = Field(..., min_length=3, max_length=10)
    bug_line: int
    explanation: str = ""

    @model_validator(mode="after")
    def clamp_line(self) -> "BugHunt":
        self.bug_line = min(max(1, self.bug_line), len(self.lines))
        return self


class Trainer(BaseModel):
    fill_blanks: FillBlanks
    bug_hunt: BugHunt


class Skills(BaseModel):
    syntax: int
    loop_logic: int
    edge_cases: int
    readability: int
    recommendation: str

    @field_validator("syntax", "loop_logic", "edge_cases", "readability", mode="before")
    @classmethod
    def clamp(cls, v: Any) -> int:
        try:
            n = int(round(float(v)))
        except (TypeError, ValueError):
            n = 50
        return max(0, min(100, n))


class DiagnosisResult(BaseModel):
    summary: str
    trace_input: str = ""
    trace: List[TraceStep] = Field(default_factory=list)
    diagnosis: Diagnosis
    trainer: Trainer
    skills: Skills

    @field_validator("trace", mode="before")
    @classmethod
    def cap_trace(cls, v: Any) -> Any:
        if isinstance(v, list):
            v = v[:25]
            for i, s in enumerate(v):
                if isinstance(s, dict) and not s.get("step"):
                    s["step"] = i + 1
        return v


# --------------------------------------------------------------------------- #
# Claude tool schema (used with tool_choice="auto" + JSON fallback)
# --------------------------------------------------------------------------- #
DIAGNOSIS_TOOL = {
    "name": "submit_diagnosis",
    "description": "Submit the complete pedagogical diagnosis of the student's Python code.",
    "input_schema": {
        "type": "object",
        "required": ["summary", "trace_input", "trace", "diagnosis", "trainer", "skills"],
        "properties": {
            "summary": {"type": "string", "description": "1–2 sentence overview of what the code does and how well."},
            "trace_input": {"type": "string", "description": "The exact stdin used for the trace (use \\n for new lines)."},
            "trace": {
                "type": "array",
                "description": "Step-by-step execution trace, 4–15 steps.",
                "items": {
                    "type": "object",
                    "required": ["step", "line", "variables", "condition", "action"],
                    "properties": {
                        "step": {"type": "integer"},
                        "line": {"type": "integer", "description": "1-based line number in the student's code."},
                        "variables": {"type": "string", "description": "Variable states AFTER the line, e.g. 'i = 2, cur_len = 3'."},
                        "condition": {"type": "string", "description": "Condition evaluated on this line with its value, e.g. 'a[2] > a[1] → True', or '—'."},
                        "action": {"type": "string", "description": "Output printed or action taken (short)."},
                    },
                },
            },
            "diagnosis": {
                "type": "object",
                "required": ["error_type", "line", "title", "explanation", "socratic_question", "hint", "fixed_code"],
                "properties": {
                    "error_type": {"type": "string", "enum": ["logic", "syntax", "edge_case", "optimal"]},
                    "line": {"type": ["integer", "null"], "description": "1-based line of the main error, null if optimal."},
                    "title": {"type": "string", "description": "Short name of the misconception (≤ 8 words)."},
                    "explanation": {"type": "string", "description": "What goes wrong, WITHOUT giving the fix."},
                    "socratic_question": {"type": "string", "description": "One guiding question that leads the student to discover the bug."},
                    "hint": {"type": "string", "description": "A second, slightly more concrete hint — still no ready answer."},
                    "fixed_code": {"type": "string", "description": "Full corrected program (shown only on request)."},
                },
            },
            "trainer": {
                "type": "object",
                "required": ["fill_blanks", "bug_hunt"],
                "properties": {
                    "fill_blanks": {
                        "type": "object",
                        "required": ["instruction", "code", "answers", "explanation"],
                        "properties": {
                            "instruction": {"type": "string"},
                            "code": {"type": "string", "description": "NEW short Python snippet (4–10 lines) with 2–3 blanks marked [[1]], [[2]], [[3]]."},
                            "answers": {
                                "type": "array",
                                "description": "answers[k] = list of accepted variants for blank k+1.",
                                "items": {"type": "array", "items": {"type": "string"}},
                            },
                            "explanation": {"type": "string"},
                        },
                    },
                    "bug_hunt": {
                        "type": "object",
                        "required": ["instruction", "lines", "bug_line", "explanation"],
                        "properties": {
                            "instruction": {"type": "string"},
                            "lines": {"type": "array", "items": {"type": "string"}, "description": "Exactly 5 code lines (keep indentation)."},
                            "bug_line": {"type": "integer", "description": "1-based index of the buggy line in `lines`."},
                            "explanation": {"type": "string"},
                        },
                    },
                },
            },
            "skills": {
                "type": "object",
                "required": ["syntax", "loop_logic", "edge_cases", "readability", "recommendation"],
                "properties": {
                    "syntax": {"type": "integer", "minimum": 0, "maximum": 100},
                    "loop_logic": {"type": "integer", "minimum": 0, "maximum": 100},
                    "edge_cases": {"type": "integer", "minimum": 0, "maximum": 100},
                    "readability": {"type": "integer", "minimum": 0, "maximum": 100},
                    "recommendation": {"type": "string", "description": "Tailored study recommendation, 2–3 sentences."},
                },
            },
        },
    },
}

LANGUAGE_RULES = {
    "ru": "Write ALL human-readable text (summary, trace conditions/actions, diagnosis, trainer instructions and explanations, recommendation) in RUSSIAN.",
    "kz": "Write ALL human-readable text (summary, trace conditions/actions, diagnosis, trainer instructions and explanations, recommendation) in KAZAKH (қазақ тілі, Cyrillic script). Use natural, correct Kazakh; keep programming terms like list, while, return as-is.",
    "en": "Write ALL human-readable text (summary, trace conditions/actions, diagnosis, trainer instructions and explanations, recommendation) in ENGLISH.",
}

SYSTEM_PROMPT = """You are a Socratic Python tutor inside a university-level educational contest platform ("Generative AI in Education").
Your job is NOT to solve the task for the student. You diagnose their reasoning and generate learning material that targets their exact misconception.

You MUST call the `submit_diagnosis` tool with the complete structured result (do NOT write conversational text before or after the tool call). Rules:

1. TRACE
  - Mentally execute the student's code on `trace_input`. Use the task's sample input; if the bug does not show on the sample, choose the SMALLEST input that reveals it and put it in `trace_input`.
  - 4–15 steps. `line` = 1-based line number in the student's numbered code. `variables` = relevant variable states after that line.
  - For long loops show the first iterations and the critical ones. For recursion show the call depth (e.g. "factorial(3) → factorial(2)").
  - If the program crashes or never terminates, the last step must show the exception / non-termination.
  - Be precise: your trace must match real Python semantics (e.g. `/` returns float, list.remove shifts indices).

2. DIAGNOSIS
  - error_type: "syntax" (code does not compile), "logic" (wrong algorithm, wrong result, crash, infinite loop or missing base case), "edge_case" (correct on typical input but fails on boundary input), "optimal" (correct and reasonable).
  - explanation describes the symptom and where it appears, but NEVER reveals the corrected line.
  - socratic_question: one open question that makes the student look at the right place (e.g. "Which value does i take on the last iteration, and which element is never compared?").
  - hint: a second, slightly more concrete nudge — still without the answer.
  - fixed_code: the full corrected program, minimal changes, same style. This is the ONLY place where the solution may appear.
  - If the code is optimal: line = null, praise briefly, ask a deeper question (complexity, alternative approach, extra edge cases); fixed_code may be an improved or identical version.

3. TRAINER (must target the same misconception, but with a DIFFERENT, NEW context — never the original task)
  - fill_blanks: 4–10 line snippet with 2–3 blanks written as [[1]], [[2]], [[3]] (each blank replaces a short expression/token). answers[k] lists all acceptable variants (e.g. ["n - 1", "n-1"]).
  - bug_hunt: exactly 5 lines of Python, exactly one line contains a bug of the same kind; bug_line is its 1-based index. Keep indentation inside the strings.

4. SKILLS (0–100, honest, evidence-based on THIS code): syntax, loop_logic (loops & conditions), edge_cases, readability. recommendation: 2–3 concrete sentences on what to practise next.

Keep texts concise and friendly, suitable for school/university students."""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def number_code(code: str) -> str:
    return "\n".join(f"{i:>3}| {line}" for i, line in enumerate(code.splitlines(), start=1))


def local_syntax_check(code: str) -> Optional[str]:
    """Compile-only check (code is never executed on the server)."""
    try:
        ast.parse(code)
        return None
    except SyntaxError as e:
        return f"SyntaxError at line {e.lineno}: {e.msg}"


def build_user_message(req: DiagnoseRequest) -> str:
    task = TASKS_BY_ID.get(req.task_id or "")
    parts: List[str] = []
    if task:
        lang = req.language
        parts.append(f"TASK {task['id']}: {task['title'][lang]}")
        parts.append(f"Statement: {task['statement']['en']}")
        parts.append(f"Input format: {task['input_format']['en']}")
        parts.append(f"Output format: {task['output_format']['en']}")
        for s in task["samples"]:
            parts.append(f"Sample input:\n{s['input']}\nSample output:\n{s['output']}")
    else:
        statement = (req.custom_statement or "").strip()
        parts.append("CUSTOM CODE (no predefined task).")
        parts.append(
            f"Task description from the student: {statement}"
            if statement
            else "No description given — infer the intended purpose from the code and judge it against that purpose."
        )

    syntax = local_syntax_check(req.code)
    parts.append(
        f"Local compile check: {syntax}" if syntax else "Local compile check: the code compiles without syntax errors."
    )
    parts.append("STUDENT CODE (line numbers added for reference, they are not part of the code):")
    parts.append(number_code(req.code))
    parts.append(LANGUAGE_RULES[req.language])
    parts.append("Call the `submit_diagnosis` tool now.")
    return "\n\n".join(parts)


def extract_json(text: str) -> Dict[str, Any]:
    """Robustly pull the first JSON object out of free text (fallback path)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in model output")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    return json.loads(re.sub(r",\s*([}\]])", r"\1", candidate))
    raise ValueError("Unbalanced JSON object in model output")


def payload_from_response(resp: Any) -> Dict[str, Any]:
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == DIAGNOSIS_TOOL["name"]:
            data = block.input
            if isinstance(data, str):
                data = json.loads(data)
            return data
    text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text")
    return extract_json(text)


ERRORS = {
    "no_key": {
        "ru": "Не задан ANTHROPIC_API_KEY. Создайте файл .env по образцу .env.example и перезапустите сервер.",
        "kz": "ANTHROPIC_API_KEY көрсетілмеген. .env.example үлгісі бойынша .env файлын жасап, серверді қайта іске қосыңыз.",
        "en": "ANTHROPIC_API_KEY is not set. Create a .env file from .env.example and restart the server.",
    },
    "auth": {
        "ru": "API-ключ Anthropic недействителен. Проверьте значение в .env.",
        "kz": "Anthropic API кілті жарамсыз. .env файлындағы мәнді тексеріңіз.",
        "en": "The Anthropic API key is invalid. Check the value in .env.",
    },
    "rate": {
        "ru": "Все модели временно перегружены или превышен лимит запросов. Подождите минуту и попробуйте снова.",
        "kz": "Барлық модельдер уақытша жүктелген немесе сұраныс лимиті асты. Бір минут күтіп, қайта көріңіз.",
        "en": "All models are temporarily overloaded or rate-limited. Wait a minute and try again.",
    },
    "conn": {
        "ru": "Нет соединения с Anthropic API. Проверьте интернет.",
        "kz": "Anthropic API-мен байланыс жоқ. Интернетті тексеріңіз.",
        "en": "Cannot reach the Anthropic API. Check your internet connection.",
    },
    "model": {
        "ru": "Ни одна из резервных моделей ({m}) не доступна для этого ключа.",
        "kz": "Бұл кілт үшін резервтік модельдердің ешқайсысы ({m}) қолжетімсіз.",
        "en": "None of the fallback models ({m}) are available for this API key.",
    },
    "invalid": {
        "ru": "AI вернул ответ в неверном формате. Попробуйте ещё раз.",
        "kz": "AI жауабы дұрыс емес форматта келді. Қайта көріңіз.",
        "en": "The AI returned a malformed answer. Please try again.",
    },
    "api": {
        "ru": "Ошибка Anthropic API: {d}",
        "kz": "Anthropic API қатесі: {d}",
        "en": "Anthropic API error: {d}",
    },
}


def err(code: str, lang: str, status: int, **fmt: Any) -> HTTPException:
    return HTTPException(status_code=status, detail=ERRORS[code][lang].format(**fmt))


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model": f"{PRIMARY_MODEL} (+{len(FALLBACK_MODELS) - 1} fallback)",
        "api_key_configured": bool(ANTHROPIC_API_KEY),
    }


@app.get("/api/tasks")
async def list_tasks() -> List[Dict[str, Any]]:
    return TASKS


@app.post("/api/diagnose")
async def diagnose(req: DiagnoseRequest) -> Dict[str, Any]:
    lang = req.language
    if client is None:
        raise err("no_key", lang, 503)
    if req.task_id and req.task_id not in TASKS_BY_ID:
        raise HTTPException(status_code=404, detail=f"Unknown task '{req.task_id}'")

    last_fail_type = "model"

    for model_name in FALLBACK_MODELS:
        messages: List[Dict[str, Any]] = [{"role": "user", "content": build_user_message(req)}]
        model_unavailable = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                resp = await client.messages.create(
                    model=model_name,
                    max_tokens=MAX_TOKENS,
                    system=SYSTEM_PROMPT,
                    tools=[DIAGNOSIS_TOOL],
                    tool_choice={"type": "auto"},
                    messages=messages,
                )
            except anthropic.AuthenticationError:
                raise err("auth", lang, 401)
            except anthropic.NotFoundError:
                log.warning("Model '%s' not found, switching to next fallback model...", model_name)
                last_fail_type = "model"
                model_unavailable = True
                break
            except anthropic.RateLimitError:
                log.warning("Model '%s' rate-limited, switching to next fallback model...", model_name)
                last_fail_type = "rate"
                model_unavailable = True
                break
            except (anthropic.APIConnectionError, anthropic.APITimeoutError):
                log.warning("Connection/timeout on '%s', switching to next fallback model...", model_name)
                last_fail_type = "conn"
                model_unavailable = True
                break
            except anthropic.APIStatusError as e:
                if getattr(e, "status_code", 0) in (429, 500, 502, 503, 529):
                    log.warning("Model '%s' overloaded (%s), trying next fallback...", model_name, e.status_code)
                    last_fail_type = "rate"
                    model_unavailable = True
                    break
                log.exception("Anthropic API error")
                raise err("api", lang, 502, d=getattr(e, "message", str(e)))

            try:
                payload = payload_from_response(resp)
                result = DiagnosisResult.model_validate(payload)
                log.info(
                    "Diagnosis OK (model=%s, task=%s, lang=%s, attempt=%d)",
                    model_name,
                    req.task_id,
                    lang,
                    attempt,
                )
                return result.model_dump()
            except (ValueError, ValidationError, json.JSONDecodeError) as e:
                last_error = str(e)[:1500]
                log.warning("Model '%s' attempt %d invalid output: %s", model_name, attempt, last_error)
                if resp.stop_reason == "max_tokens":
                    last_error += " (output was truncated — keep texts shorter and the trace ≤ 12 steps)"
                messages = [
                    {
                        "role": "user",
                        "content": build_user_message(req)
                        + "\n\nIMPORTANT: a previous answer failed validation with this error:\n"
                        + last_error
                        + "\nFix it and call `submit_diagnosis` now with a complete, valid object.",
                    }
                ]

        if not model_unavailable:
            log.warning("Model '%s' failed validation twice, trying next fallback model...", model_name)
            last_fail_type = "invalid"

    if last_fail_type == "model":
        raise err("model", lang, 400, m=", ".join(FALLBACK_MODELS))
    raise err(last_fail_type, lang, 502)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)