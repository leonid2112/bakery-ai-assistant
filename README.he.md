# מאפיית דמו: הכשרה ותמיכה לעובדי מאפייה

> English overview: [README.md](README.md). This file has the team's Hebrew setup notes for the Streamlit version.

אבטיפוס להאקתון HIT AI for Good. שלושה מסכים: ניהול ידע, עוזר לעובד וסימולציית הכשרה. כל הנתונים הם נתוני דמו.

## התקנה והרצה

נדרש Python 3.11 ומעלה. מריצים מהתיקייה הראשית של הפרויקט:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## משתני סביבה

יוצרים קובץ `.env` מקומי בתיקייה הראשית. הקובץ לא נכנס ל-Git.

| משתנה | חובה | שימוש |
|---|---|---|
| `OPENAI_API_KEY` | כן, ל-AI חי | מפתח הספק |
| `OPENAI_MODEL` | לפי `core/llm.py` | מודל השפה |
| `OPENAI_BASE_URL` | לא | ספק אחר שתואם ל-OpenAI |
| `OPENAI_TRANSCRIBE_MODEL` | לא | תמלול, ברירת מחדל `gpt-transcribe` |
| `OPENAI_TTS_MODEL` | לא | השמעה, ברירת מחדל `gpt-4o-mini-tts` |
| `OPENAI_TTS_VOICE` | לא | קול, ברירת מחדל `alloy` |

הספק הודיע שמודל ההשמעה `gpt-4o-mini-tts` ייסגר ב-6 בינואר 2027.

### שימוש ב-Gemini

מפתח אחד של Gemini API מספיק לטקסט, לתמונות ולקול:

```
OPENAI_API_KEY=
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
OPENAI_MODEL=gemini-3.8-flash
```

אם רק הקול של גוגל והטקסט אצל ספק אחר, מגדירים את מפתח הקול בנפרד ב-`GEMINI_API_KEY`. אפשר לשנות גם את `GEMINI_TTS_VOICE` (ברירת מחדל `Kore`), `GEMINI_TTS_MODEL` ו-`GEMINI_TRANSCRIBE_MODEL`.

בדיקת קול עם המפתח האמיתי: `python -m core.audio`

## מצב בדיקה ללא AI

`HIT_DEV_MOCK=1` מפעיל תשובות קבועות מ-`dev/mock_backend.py`, ורק עבור רכיבים שעדיין לא מוזגו. על המסך מופיעה אזהרה שזה לא AI חי.

```bash
HIT_DEV_MOCK=1 streamlit run app.py                # macOS / Linux
$env:HIT_DEV_MOCK=1; streamlit run app.py          # PowerShell
```

אחרי מיזוג כל הרכיבים מוחקים את ההפעלה שלו ב-`ui/simulator.py` (הפונקציה `_load`). הבדיקות האוטומטיות משתמשות ב-`dev/mock_backend.py`, ולכן הקובץ עצמו יכול להישאר.

## בדיקות

```bash
python -m pytest -q
```

הבדיקות לא קוראות ל-API אמיתי. רכיב שעדיין לא מוזג מסומן `skipped`.

אחרי המיזוג בודקים ידנית עם מפתח אמיתי:

- [ ] מבצע שהמנהל אישר מופיע בתשובת הצ'אט
- [ ] סימולציה מלאה מסתיימת במשוב
- [ ] "התחל את התרגול הבא" פותח שיחה חדשה
- [ ] שאלה על אלרגן לא ידוע לא מקבלת תשובה מומצאת
- [ ] בלי מפתח מופיעה שגיאה ברורה והאפליקציה לא קורסת
- [ ] הקלטה והשמעה בעברית, אם מציגים קול

## תרחיש הדמו

1. ניהול ידע: מזינים מבצע בשפה חופשית, בודקים את הטיוטה ומאשרים.
2. עוזר לעובד: שואלים על המבצע ומראים את המקור.
3. עוזר לעובד: שואלים על אלרגנים חסרים ומראים שאין המצאה.
4. סימולציית הכשרה: עונים ללקוח כמה פעמים ומקבלים משוב.
5. מתחילים את התרגול המומלץ.

## מגבלות

- אין אימות משתמשים. המעבר בין המסכים אינו מנגנון הרשאות.
- הציונים הם מדדי תרגול, לא הערכה רשמית של עובד.
- קול הוא תוספת ניסיונית. ההקלטה נשלחת לספק ה-AI לתמלול.
- לא נמדד שיפור במכירות או בהכשרה.
- האיורים ב-`assets/` מקוריים ונוצרו עבור הפרויקט.
