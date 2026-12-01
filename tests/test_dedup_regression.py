#!/usr/bin/env python3
"""Регресія на дублі та гібриди в емісіях.

Кейси взяті з реального прогону (ticker_news.jsonl @294307f6, alhadath,
26.11.2026, 20 хв): дві з 29 новин повторювали попередню.

Запуск:  python3 tests/test_dedup_regression.py
         (або pytest tests/)
"""
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.disable(logging.CRITICAL)

from ticker_assembler import TickerAssembler, TickerFragment  # noqa: E402

# #5 у реальному виході
NEWS_5 = ("مصادر الحدث وشيار زيباري يجري مفاوضات مع كتل سياسية فيب بغداد "
          "للتمهيد لجولة مباحثات")
# #6 — та сама стрічка, перечитана з зони дублювання наступної панорами:
# голова обрізана (مفاوضات → وضات), у хвості двоє нових слів
NEWS_6_REREAD = "وضات مع كتل سياسية في بغداد للتمهيد لجولة مباحثات مع أربيل"
# #7 і #8 — хвіст #7 (8 слів поспіль) склеєний з НОВИМ заголовком
NEWS_7 = ("الاتحاد الوطني الكردستاني نفوض طالباني باتخاذ أي قرار بخصوص "
          "حكومة بغداد")
NEWS_8_HYBRID = ("تانى نفوض طالبانى باتخاذ أي قرار بخصوص حكومة بغداد "
                 "الاتحاد الوطني الكردستاني نرفض دخول أي قوات عراقية للإقليم")
NEWS_8_REAL = "الاتحاد الوطني الكردستاني نرفض دخول أي قوات عراقية للإقليم"
# не повʼязана новина — контроль на хибні спрацювання
NEWS_UNRELATED = "محافظ أربيل بإقليم كردستان العراق يدعو إلى تظاهرات اليوم"


def _tail(text, **kw):
    kw.setdefault("tail_of_saved", True)
    kw.setdefault("left_incomplete", False)
    return TickerFragment(text=text, timestamp=1.0, frame_index=1,
                          confidence=0.95, **kw)


# ─────────────────────────── асемблер (А5в) ───────────────────────────

def test_tail_of_saved_does_not_start_new_message():
    """T-хвіст при ПОРОЖНЬОМУ буфері не має ставати окремою новиною.

    D1 і ПРАВИЛО 2 (сервіс) та А5б (асемблер) починаються з `if cur_w`,
    а save_now() чистить буфер після кожної F-групи — тож на групі 0
    нової панорами захисту не лишалось.
    """
    a = TickerAssembler("test")
    a.recent_messages.append(NEWS_5)

    ok, reason = a.add_fragment(_tail(NEWS_6_REREAD))

    assert ok is True
    assert reason == "duplicate_history", reason
    assert a.current_message is None, "перечитаний хвіст створив нову новину"


def test_genuinely_new_tail_still_accepted():
    """Контроль: не повʼязаний текст у тій самій позиції проходить."""
    a = TickerAssembler("test")
    a.recent_messages.append(NEWS_5)

    ok, reason = a.add_fragment(_tail(NEWS_UNRELATED))

    assert ok is True
    assert reason == "started", reason
    assert a.current_message is not None


def test_head_fragment_never_dropped():
    """Контроль: H-голова (left_incomplete=True) не підпадає під А5в."""
    a = TickerAssembler("test")
    a.recent_messages.append(NEWS_5)

    ok, reason = a.add_fragment(_tail(NEWS_6_REREAD, left_incomplete=True))

    assert reason == "started", reason
    assert a.current_message is not None


def test_repeat_run_vs_recent_scores():
    a = TickerAssembler("test")
    a.recent_messages.append(NEWS_5)

    run, share = a._repeat_run_vs_recent(
        a.normalize_arabic_text(NEWS_6_REREAD).split())
    assert run >= 4 and share >= 0.6, (run, share)

    run2, share2 = a._repeat_run_vs_recent(
        a.normalize_arabic_text(NEWS_UNRELATED).split())
    assert not (run2 >= 4 and share2 >= 0.6), (run2, share2)


# ──────────────────────── сервіс (D16, ФІЛЬТР 3b) ────────────────────────

def _service_probe():
    """TickerService без __init__ — потрібні лише поля дедуплікації."""
    from ticker_service import TickerService
    s = TickerService.__new__(TickerService)
    s.ocr_lang = 'ar'
    s.assembler = TickerAssembler("test")
    s.emitted_norm = []
    s.emitted_ids = []
    s.EMITTED_KEEP = 60
    s.SHARED_RUN_MIN = 4
    s.SHARED_RUN_DROP = 0.6
    s._supersedes_id = None
    return s


def _remember(s, text, mid):
    s.emitted_norm.append(s._normalize_text(text))
    s.emitted_ids.append(mid)


def test_hybrid_is_detected_despite_being_longer():
    """Гібрид «хвіст емітованої новини + новий заголовок».

    Усі гейти ФІЛЬТРА 4 завʼязані на схожість довжин, а гібрид ДОВШИЙ за
    оригінал (18 слів проти 11), тож проходив їх усі — попри те, що всі
    11 слів оригіналу є в ньому (fuzzy_word_overlap = 1.00).
    """
    s = _service_probe()
    _remember(s, NEWS_7, "id7")

    assert s._check_emission_duplicate(NEWS_8_HYBRID) is None, \
        "ФІЛЬТР 4 раптом ловить гібрид — тест застарів"

    run, at, sid, sw = s._shared_run_with_emitted(
        s._normalize_text(NEWS_8_HYBRID).split())
    assert run >= 8 and at <= 1 and sid == "id7", (run, at, sid)


def test_hybrid_trimmed_to_real_news():
    """Зріз голови має лишити саме нову новину, а не викинути запис."""
    s = _service_probe()
    _remember(s, NEWS_7, "id7")

    words = NEWS_8_HYBRID.split()
    run, at, _sid, _sw = s._shared_run_with_emitted(
        s._normalize_text(NEWS_8_HYBRID).split())
    rest = ' '.join(words[at + run:])

    assert rest == NEWS_8_REAL, rest


def test_reread_is_repeat_not_news():
    """Перечитана стрічка: прогін рве OCR-помилка, але overlap тримає."""
    s = _service_probe()
    _remember(s, NEWS_5, "id5")

    cand = s._normalize_text(NEWS_6_REREAD).split()
    run, at, _sid, sw = s._shared_run_with_emitted(cand)
    assert run >= s.SHARED_RUN_MIN, run
    assert at > 1, "прогін не на початку → це не зріз, а повтор"
    assert s._fuzzy_word_overlap(cand, sw) >= s.SHARED_RUN_DROP


def test_unrelated_news_survives():
    """Контроль на хибні спрацювання D16."""
    s = _service_probe()
    _remember(s, NEWS_5, "id5")
    _remember(s, NEWS_7, "id7")

    cand = s._normalize_text(NEWS_UNRELATED).split()
    run, _at, _sid, sw = s._shared_run_with_emitted(cand)
    assert not (run >= s.SHARED_RUN_MIN and sw
                and s._fuzzy_word_overlap(cand, sw) >= s.SHARED_RUN_DROP)


if __name__ == "__main__":
    failed = skipped = 0
    for name, fn in sorted(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        try:
            fn()
            print(f"✅ {name}")
        except ImportError as exc:        # ticker_service тягне cv2/numpy
            skipped += 1
            print(f"⏭️  {name}: пропущено ({exc})")
        except AssertionError as exc:
            failed += 1
            print(f"❌ {name}: {exc}")
        except Exception as exc:          # напр. метод ще не існує
            failed += 1
            print(f"❌ {name}: {type(exc).__name__}: {exc}")
    print(f"\nпровалено: {failed}, пропущено: {skipped}")
    sys.exit(1 if failed else 0)
