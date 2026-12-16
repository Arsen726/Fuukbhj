import json
import math
import os
from pathlib import Path
import re
import telebot
from google import genai
from google.genai import types

BOT_TOKEN = (
    os.getenv("BOT_TOKEN")
    or "9058730009:AAHKJAARii41czQLyDJhQuCP8Kl6bE_m5g4"
)
GEMINI_KEY = (
    os.getenv("GEMINI_KEY")
    or "AQ.Ab8RN6LNQhqeELCNG9hWL7PgQ9aNZXqYzNQGjoYvQFpTq4Z_zA"
)
DATA_FILE = Path("ladder_data.json")
MODEL_ID = "gemini-4-hydrogen"

bot = telebot.TeleBot(BOT_TOKEN)
client = genai.Client(api_key=GEMINI_KEY)

SYSTEM_PROMPT = """
Ты жесткий, прагматичный спортивный аналитик и риск-менеджер для "лесенки".
Твоя задача — анализировать live-статистику матча (по тексту или скриншоту) и давать четкий разбор.

Правила глубокого анализа:
1. Опирайся ТОЛЬКО на переданные цифры и расчеты (счет, минута, xG, удары в створ, всего ударов, опасные атаки, владение, карточки/удаления, вероятности). Ничего не выдумывай. Если ключевых данных не хватает — прямо напиши, чего именно не хватает для точного вывода.
2. Отличай реальное давление от "шума":
   - Высокое владение без ударов в створ и xG = владение ради владения.
   - Много ударов в створ при низком xG = дальние/слабые удары.
   - Высокий xG при текущем счете 0:0 или ничьей = команда недобирает по реализации, но важно смотреть, сколько осталось времени.
3. Обязательно проверь КОНТР-АРГУМЕНТ: какой сценарий сломает рекомендацию (например, контратака, сушка игры в концовке, низкий темп).
4. Сверка с [МАТЕМАТИЧЕСКАЯ ОЦЕНКА PYTHON]: опирайся на эти расчеты. Если по скриншоту видны более точные цифры — укажи расхождение и пересчитай логику по ним.
5. Для лесенки: предлагай исход только если он реально вписывается в логику матча и риск оправдан. Если цифры спорные — пиши "СКИП".

Формат ответа:
- Разбор цифр и давления (счет, минута, xG/удары, темп)
- Контр-аргумент (что может пойти не так)
- Рекомендация для лесенки / live (или СКИП)
- Риск: Низкий / Средний / Высокий
"""


def poisson_pmf(k: int, lam: float) -> float:
  if lam <= 0:
    return 1.0 if k == 0 else 0.0
  return math.exp(-lam) * (lam**k) / math.factorial(k)


def extract_pair(
    text: str, pattern_prefix: str
) -> tuple[float | None, float | None]:
  m = re.search(
      rf"{pattern_prefix}[^0-9\n]{{0,18}}(\d+(?:\.\d+)?)\s*[-–/:|;,\s]+\s*(\d+(?:\.\d+)?)",
      text,
      re.IGNORECASE,
  )
  if not m:
    return None, None
  return float(m.group(1)), float(m.group(2))


def extract_match_data(text: str) -> dict:
  t = text.replace(",", ".")
  parsed: dict = {}

  m_min = re.search(
      r"(?:мин(?:ута)?\.?\s*|#?\s*)(\d{1,3})\s*(?:'|мин)?", t, re.IGNORECASE
  )
  if m_min:
    minute = int(m_min.group(1))
    if 1 <= minute <= 120:
      parsed["minute"] = minute

  m_score = re.search(
      r"(?:счет|счёт|score)?[^0-9\n]{0,10}\b(\d{1,2})\s*[:\-]\s*(\d{1,2})\b",
      t,
      re.IGNORECASE,
  )
  if m_score:
    h, a = int(m_score.group(1)), int(m_score.group(2))
    if h <= 15 and a <= 15:
      parsed["score_home"] = h
      parsed["score_away"] = a

  xh, xa = extract_pair(t, r"xg")
  if xh is not None:
    parsed["xg_home"] = xh
    parsed["xg_away"] = xa

  sh, sa = extract_pair(t, r"(?:в\s*створ|створ|on\s*target|sot)")
  if sh is not None:
    parsed["sot_home"] = int(sh)
    parsed["sot_away"] = int(sa)

  tsh, tsa = extract_pair(t, r"(?:удары|всего\s*ударов|shots)")
  if tsh is not None:
    parsed["shots_home"] = int(tsh)
    parsed["shots_away"] = int(tsa)

  dah, daa = extract_pair(t, r"(?:опасн\w*\s*атак\w*|dangerous\s*attacks)")
  if dah is not None:
    parsed["da_home"] = int(dah)
    parsed["da_away"] = int(daa)

  parsed["red_card_mentioned"] = bool(
      re.search(
          r"(?:красн\w*|удалил\w*|удален\w*|red\s*card|в меньшинств\w*|10\s*(?:против|vs|x)\s*11|11\s*(?:против|vs|x)\s*10)",
          t,
          re.IGNORECASE,
      )
  )
  return parsed


def calculate_match_metrics(data: dict) -> str | None:
  xg_home = data.get("xg_home")
  xg_away = data.get("xg_away")
  sot_home = data.get("sot_home")
  sot_away = data.get("sot_away")
  da_home = data.get("da_home")
  da_away = data.get("da_away")
  minute = data.get("minute")
  score_home = data.get("score_home", 0)
  score_away = data.get("score_away", 0)
  red_card = data.get("red_card_mentioned", False)

  if (
      xg_home is None
      and xg_away is None
      and sot_home is None
      and sot_away is None
      and da_home is None
      and da_away is None
  ):
    return None

  curr_min = minute if minute is not None else 45
  eff_min = max(5, min(curr_min, 90))
  rem_ratio = max(0.0, (90 - min(curr_min, 90)) / 90.0)

  if xg_home is not None or xg_away is not None:
    xh = xg_home if xg_home is not None else ((sot_home or 0) * 0.11)
    xa = xg_away if xg_away is not None else ((sot_away or 0) * 0.11)

    sot_adj_h = (
        (((sot_home or 0) * 0.09) - xh) * 0.25 if sot_home is not None else 0.0
    )
    sot_adj_a = (
        (((sot_away or 0) * 0.09) - xa) * 0.25 if sot_away is not None else 0.0
    )
    underperf_h = max(-0.5, min(0.8, xh - score_home)) * 0.15
    underperf_a = max(-0.5, min(0.8, xa - score_away)) * 0.15

    rate_h = max(0.08, (xh / eff_min) * 90.0 + sot_adj_h + underperf_h)
    rate_a = max(0.08, (xa / eff_min) * 90.0 + sot_adj_a + underperf_a)
  elif sot_home is not None or sot_away is not None:
    rate_h = max(0.08, (((sot_home or 0) * 0.11) / eff_min) * 90.0)
    rate_a = max(0.08, (((sot_away or 0) * 0.11) / eff_min) * 90.0)
  else:
    rate_h = max(0.08, (((da_home or 0) * 0.022) / eff_min) * 90.0)
    rate_a = max(0.08, (((da_away or 0) * 0.022) / eff_min) * 90.0)

  lam_h = rate_h * rem_ratio
  lam_a = rate_a * rem_ratio

  p_home_goal = 1.0 - math.exp(-lam_h)
  p_away_goal = 1.0 - math.exp(-lam_a)
  p_any_goal = 1.0 - math.exp(-(lam_h + lam_a))
  p_no_goal = math.exp(-(lam_h + lam_a))

  p_h_win = p_draw = p_a_win = 0.0
  for gh in range(6):
    ph = poisson_pmf(gh, lam_h)
    for ga in range(6):
      pa = poisson_pmf(ga, lam_a)
      prob = ph * pa
      fh, fa = score_home + gh, score_away + ga
      if fh > fa:
        p_h_win += prob
      elif fh == fa:
        p_draw += prob
      else:
        p_a_win += prob

  tot = p_h_win + p_draw + p_a_win
  if tot > 0:
    p_h_win /= tot
    p_draw /= tot
    p_a_win /= tot

  sq_lines = []
  if xg_home is not None and sot_home and sot_home > 0:
    sq_lines.append(f"Хозяева: {xg_home / sot_home:.2f} xG/удар в створ")
  if xg_away is not None and sot_away and sot_away > 0:
    sq_lines.append(f"Гости: {xg_away / sot_away:.2f} xG/удар в створ")

  lines = [
      "[МАТЕМАТИЧЕСКАЯ ОЦЕНКА PYTHON]",
      (
          f"Минута: {curr_min}' (остаток к 90': {rem_ratio*100:.0f}%) | Текущий"
          f" счет: {score_home}:{score_away}"
      ),
      (
          "Ожидаемые голы до конца (lambda): Хозяева"
          f" {lam_h:.2f} | Гости {lam_a:.2f} | Всего до конца {lam_h + lam_a:.2f}"
      ),
      (
          "Голы до конца: хотя бы 1 гол"
          f" {p_any_goal*100:.1f}% (0 голов {p_no_goal*100:.1f}%) | Гол хозяев"
          f" {p_home_goal*100:.1f}% | Гол гостей {p_away_goal*100:.1f}%"
      ),
      (
          "Итоговый исход (счет + остаток): П1"
          f" {p_h_win*100:.1f}% | X {p_draw*100:.1f}% | П2 {p_a_win*100:.1f}% |"
          f" 1X {(p_h_win+p_draw)*100:.1f}% | X2 {(p_a_win+p_draw)*100:.1f}%"
      ),
  ]
  if sq_lines:
    lines.append("Острота ударов: " + " | ".join(sq_lines))
  if red_card:
    lines.append(
        "ВНИМАНИЕ: в тексте отмечено удаление/красная карточка — учитывай"
        " влияние на темп."
    )
  return "\n".join(lines)


def load_data() -> dict:
  if DATA_FILE.exists():
    try:
      return json.loads(DATA_FILE.read_text(encoding="utf-8"))
    except Exception:
      pass
  return {}


def save_data(data: dict) -> None:
  DATA_FILE.write_text(
      json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
  )


def get_user_ladder(chat_id: int) -> dict | None:
  return load_data().get(str(chat_id))


def set_user_ladder(chat_id: int, ladder: dict | None) -> None:
  data = load_data()
  key = str(chat_id)
  if ladder is None:
    data.pop(key, None)
  else:
    data[key] = ladder
  save_data(data)


def format_ladder_context(ladder: dict | None) -> str:
  if not ladder or not ladder.get("active"):
    return "Лесенка сейчас не запущена (режим обычного live-анализа)."
  implied_prob = (1.0 / ladder["target_odds"]) * 100.0
  return (
      "Активная лесенка:\n"
      f"- Стартовый банк: {ladder['start_bank']}\n"
      f"- Текущий банк (ставка на шаг): {ladder['current_bank']}\n"
      f"- Текущий шаг: #{ladder['step']}\n"
      f"- Целевой кэф лесенки: {ladder['target_odds']} (базовая безубыточная"
      f" вероятность кэфа ~{implied_prob:.1f}%)\n"
      f"- Серия заходов подряд: {ladder['streak']}"
  )


def ask_gemini(
    user_text: str, image_bytes: bytes | None = None, mime_type: str = "image/jpeg"
) -> str:
  contents = [user_text]
  if image_bytes:
    contents.append(types.Part.from_bytes(data=image_bytes, mime_type=mime_type))

  response = client.models.generate_content(
      model=MODEL_ID,
      contents=contents,
      config=types.GenerateContentConfig(
          system_instruction=SYSTEM_PROMPT,
          temperature=0.2,
      ),
  )
  return response.text or "Модель вернула пустой ответ."


@bot.message_handler(commands=["start", "help"])
def cmd_help(message):
  bot.reply_to(
      message,
      "Обычный бот запущен (polling + gemini-4-hydrogen).\n\n"
      "Команды лесенки:\n"
      "/start_ladder <сумма> [кэф] — старт, например: /start_ladder 500 1.40\n"
      "/status — текущее состояние лесенки\n"
      "/win <кэф> — шаг зашел, например: /win 1.38\n"
      "/loss — шаг не зашел\n"
      "/reset — сбросить лесенку\n\n"
      "Отправь текст со статистикой или скриншот матча.",
  )


@bot.message_handler(commands=["start_ladder"])
def cmd_start_ladder(message):
  parts = message.text.split()
  if len(parts) < 2:
    bot.reply_to(message, "Укажи сумму: /start_ladder 500 1.40")
    return
  try:
    start_bank = round(float(parts[1].replace(",", ".")), 2)
    target_odds = (
        round(float(parts[2].replace(",", ".")), 2) if len(parts) >= 3 else 1.40
    )
    if start_bank <= 0 or target_odds <= 1.0:
      raise ValueError()
  except ValueError:
    bot.reply_to(message, "Проверь числа. Пример: /start_ladder 500 1.40")
    return

  set_user_ladder(
      message.chat.id,
      {
          "active": True,
          "start_bank": start_bank,
          "current_bank": start_bank,
          "step": 1,
          "target_odds": target_odds,
          "streak": 0,
      },
  )
  bot.reply_to(
      message,
      "Лесенка запущена!\n"
      f"Шаг #1 | Банк: {start_bank} | Целевой кэф: {target_odds}",
  )


@bot.message_handler(commands=["status"])
def cmd_status(message):
  bot.reply_to(message, format_ladder_context(get_user_ladder(message.chat.id)))


@bot.message_handler(commands=["win"])
def cmd_win(message):
  ladder = get_user_ladder(message.chat.id)
  if not ladder or not ladder.get("active"):
    bot.reply_to(
        message, "Нет активной лесенки. Запусти через /start_ladder <сумма>."
    )
    return
  parts = message.text.split()
  odds = ladder["target_odds"]
  if len(parts) >= 2:
    try:
      odds = float(parts[1].replace(",", "."))
      if odds <= 1.0:
        raise ValueError()
    except ValueError:
      bot.reply_to(message, "Некорректный кэф. Пример: /win 1.42")
      return
  ladder["current_bank"] = round(ladder["current_bank"] * odds, 2)
  ladder["step"] += 1
  ladder["streak"] += 1
  set_user_ladder(message.chat.id, ladder)
  bot.reply_to(
      message,
      f"Плюс по кэфу {odds}!\n"
      f"Новый банк (шаг #{ladder['step']}): {ladder['current_bank']}\n"
      f"Серия: {ladder['streak']}",
  )


@bot.message_handler(commands=["loss"])
def cmd_loss(message):
  ladder = get_user_ladder(message.chat.id)
  if not ladder or not ladder.get("active"):
    bot.reply_to(message, "Активной лесенки нет.")
    return
  lost_amount = ladder["current_bank"]
  set_user_ladder(message.chat.id, None)
  bot.reply_to(
      message,
      f"Минус на шаге #{ladder['step']} (потеряно: {lost_amount}). Лесенка"
      " остановлена.",
  )


@bot.message_handler(commands=["reset"])
def cmd_reset(message):
  set_user_ladder(message.chat.id, None)
  bot.reply_to(message, "Лесенка сброшена.")


@bot.message_handler(content_types=["photo"])
def handle_photo(message):
  status_msg = bot.reply_to(message, "Читаю скриншот и считаю вероятности...")
  try:
    file_info = bot.get_file(message.photo[-1].file_id)
    img_bytes = bot.download_file(file_info.file_path)

    ladder = get_user_ladder(message.chat.id)
    caption = message.caption.strip() if message.caption else ""
    parsed = extract_match_data(caption) if caption else {}
    metrics = calculate_match_metrics(parsed) if parsed else None

    parts = [format_ladder_context(ladder)]
    parts.append(
        f"Подпись к скриншоту: {caption}"
        if caption
        else (
            "Проанализируй скриншот live-статистики матча и выполни глубокий"
            " разбор."
        )
    )
    if metrics:
      parts.append(metrics)

    result = ask_gemini("\n\n".join(parts), image_bytes=img_bytes)
    bot.edit_message_text(
        result, chat_id=message.chat.id, message_id=status_msg.message_id
    )
  except Exception as e:
    bot.edit_message_text(
        f"Ошибка при анализе скриншота: {e}",
        chat_id=message.chat.id,
        message_id=status_msg.message_id,
    )


@bot.message_handler(content_types=["text"])
def handle_text(message):
  if message.text.startswith("/"):
    return
  status_msg = bot.reply_to(message, "Считаю вероятности и анализирую...")
  try:
    ladder = get_user_ladder(message.chat.id)
    parsed = extract_match_data(message.text)
    metrics = calculate_match_metrics(parsed)

    parts = [
        format_ladder_context(ladder),
        f"Данные матча:\n{message.text}",
    ]
    if metrics:
      parts.append(metrics)

    result = ask_gemini("\n\n".join(parts))
    bot.edit_message_text(
        result, chat_id=message.chat.id, message_id=status_msg.message_id
    )
  except Exception as e:
    bot.edit_message_text(
        f"Ошибка запроса к ИИ: {e}",
        chat_id=message.chat.id,
        message_id=status_msg.message_id,
    )


if __name__ == "__main__":
  bot.remove_webhook()
  bot.polling(none_stop=True)
