# bogsony ai

Локальная консоль Ивана (Бог Сони). В проекте сохранён лор Sony. Релиз переведён в пассивную поддержку.

## Запуск

Распакуйте проект целиком и выполните команды из его папки в PowerShell.

```powershell
python -B -S freeze_check.py
python main.py --no-pin
```

Для работы консоли, HTTP-моделей и внешнего API достаточно Python 3.10 или новее. Для встроенных весов `.pt`, локального зрения и полного прогона установите зависимости в отдельное окружение.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -B freeze_check.py --strict
& .\.venv\Scripts\python.exe main.py --no-pin
```

Архив включает датасет и исходники. Для осмысленной генерации подключите локальную модель, загрузите готовые веса `v1.0.pt` в папку `models` каталога данных или обучите встроенную модель через `/admin` и `/train v1.0 dialogs.jsonl --epochs 1`. Ключ `--instantiate` создаёт случайные веса для технической проверки.

В консоли `/help` показывает команды, `/about` — сведения о проекте. Обычному пользователю доступны `/api`, личные `/user-presets` и режимы агента `ask`, `auto`, `full`.

## Справка

- Запуск, резервные копии, восстановление и границы поддержки — [MAINTENANCE.md](MAINTENANCE.md).
- Команды и форматы данных — [COMMANDS.txt](COMMANDS.txt).
- Проверки релиза — [CHECKLIST.txt](CHECKLIST.txt).
- Подключение моделей и адаптеров — [LOCAL_MODELS.txt](LOCAL_MODELS.txt).
