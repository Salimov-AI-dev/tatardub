# Локальная разработка Windows

Python 3.12.12 установлен внутри исходной workspace в `.tools/python`, без изменения PATH.
Для новых терминалов перед uv:

```powershell
cd 'C:\Users\abrah\Desktop\Tatar Dub'
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Get-Location) '.tools/python'
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.cache/uv'
uv sync --project tatardub --frozen --python 3.12.12
uv run --project tatardub --frozen tatardub doctor
uv run --project tatardub --frozen pytest tatardub/tests
uv run --project tatardub --frozen ruff check tatardub/src tatardub/tests
```

Лаборатория (первый запуск скачивает модель; результаты не в Git):

```powershell
cd 'C:\Users\abrah\Desktop\Tatar Dub\tatardub-lab'
$env:HF_HOME = Join-Path (Get-Location) '.cache/huggingface'
uv sync --frozen --python 3.12.12
uv run --frozen tatardub-bench --output results/my-review --accept-research-license
uv run --frozen pytest
```

FFmpeg/FFprobe для следующей итерации можно установить в обычном PowerShell:

```powershell
winget install --id Gyan.FFmpeg --exact --version 9.0.1
# Затем открыть новый терминал:
ffmpeg -version
ffprobe -version
```

Это команда для пользователя, она в этой итерации не выполнялась. Пакет:
[winget manifest](https://github.com/microsoft/winget-pkgs/tree/master/manifests/g/Gyan/FFmpeg).
Сборку FFmpeg и её лицензионные опции проверить отдельно перед распространением.

Изолированный Linux CPU test: из `tatardub-infra` выполнить
`docker compose -f compose.cpu-test.yml run --build --rm core-tests`.
В обычной Codex sandbox Docker daemon/сеть могут быть недоступны; не путать это с
отсутствием Docker. В этой сессии проверка с разрешённым расширенным доступом успешна.
