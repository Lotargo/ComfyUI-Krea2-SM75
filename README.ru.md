# ComfyUI-Krea2-SM75

[English](README.md) · **Русский**

**Автоматическое CUDA-ускорение поддерживаемых графов Krea 2 на NVIDIA Turing (SM75) с точным совпадением RGB.**

> **Это не нода для графа:** расширение сейчас регистрирует `NODE_CLASS_MAPPINGS = {}` и включается автоматически при старте ComfyUI. После строгой проверки версий, SHA-256 исходников и свойств тензоров оно подменяет `Attention.forward`, `RMSNorm.forward` и `SingleStreamBlock.forward`. Отдельной ноды в поиске или меню ComfyUI нет.

> **Статус ComfyUI Manager:** в репозиторий добавлены `pyproject.toml`, `requirements.txt` и безопасный хук `install.py`, поэтому его можно ставить через **ComfyUI Manager → Install via Git URL**. В **Comfy Registry** пакет пока не опубликован (нужен зарегистрированный `PublisherId` в `pyproject.toml`), и готовых бинарников `.dll`/`.so` в релизах нет. Если при запуске `install.py` тулчейн CUDA недоступен, скрипт выведет инструкцию и оставит штатный PyTorch без поломки запуска ComfyUI.

В ранних архивных сериях на исходном Moody v4 медиана составляла **49,425 с на кадр**. Прямая конвертация в W4A4 ConvRot (инструменты из [SM75 Quant Lab](https://github.com/Lotargo/sm75-quant-lab/blob/main/README.ru.md)) вместе с этим расширением довела прогретую генерацию **896 × 1152** (8 шагов) до **13,889 с** на RTX 2070 Super (8 ГиБ VRAM). На фиксированных весах W4A4 наши CUDA-ядра дополнительно сократили время на **15,55%**, и **все 15 из 15 пар** (включая прогревы) совпали по RGB со штатным исполнением.

[Установка из исходников](#установка-из-исходников) · [Совместимость](#совместимость) · [Готовые workflow](#готовые-workflow) · [Сравнение с Turing Utils](#сравнение-с-turing-utils) · [Облачная проверка](#облачная-проверка) · [Полные данные](benchmarks/comparison.md) · [Krea2 Fast (SM75)](https://github.com/Lotargo/ComfyUI-Krea2-Fast-SM75/blob/main/README.ru.md) · [INT8 CLIP Fast (SM75)](https://github.com/Lotargo/ComfyUI-INT8-CLIP-SM75/blob/main/README.ru.md) · [Релизы Strata Forge](https://github.com/Lotargo/sm75-llm-lab/releases)

## Установка из исходников

Собирайте в том же окружении Python, из которого запускается ComfyUI.

- **CUDA Toolkit 13.0** (`nvcc` в `PATH`).
- **Windows:** Visual Studio 2022 с **MSVC 14.43**, запуск из x64 Developer PowerShell для этого набора инструментов.
- **Linux:** совместимый с CUDA компилятор C++ и `nvcc` в `PATH`.

Из каталога ComfyUI выполните:

```powershell
cd custom_nodes
git clone https://github.com/Lotargo/ComfyUI-Krea2-SM75.git
cd ComfyUI-Krea2-SM75
git clone https://github.com/NVIDIA/cutlass.git cutlass
git -C cutlass checkout da5e086dab31d63815acafdac9a9c5893b1c69e2
python build.py --cutlass cutlass
```

Сборка создаст три библиотеки в каталоге расширения:

- **Windows:** `grouped.dll`, `edge.dll`, `blocks.dll`
- **Linux:** `libgrouped_sm75.so`, `libedge_sm75.so`, `libblocks_sm75.so`

Перезапустите ComfyUI и проверьте в журнале сервера строки:

```text
[Krea2-SM75] ready, guarded FP16 attention
[Krea2-SM75] ready, guarded FP16 block operations
[Krea2-SM75] ready, guarded 0-ULP INT8 ConvRot specialization
```

Держите рядом `__init__.py`, `grouped.py`, `edge_ops.py`, `block_ops.py`, `block_patch.py`, `int8_patch.py` и три собранные библиотеки для вашей ОС. Все три библиотеки прошли сборку и загрузку на Linux; облачная серия T4 выполнялась на эквивалентной Linux-адаптации предыдущей ревизии. [Данные проверки сборки](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/cloud/linux-portability-verification.json).

### Управление и журнал

- Используйте обычный граф Krea 2 и штатную ноду **Load Diffusion Model**.
- На первой встретившейся форме тензоров выполняется полная проверка совпадения с PyTorch с записью `verified L=...` (внимание), `verified` с именем операции блока или `INT8 ... Turing GEMM verified` (0-ULP INT8 ConvRot), поэтому первый кадр может занять больше времени.
- Каждые 224 ускоренных вызова или блока в лог выводятся счётчики.
- **Только внимание (отключить ядра блоков):** задайте `KREA2_SM75_BLOCKS_DISABLE=1` перед запуском ComfyUI.
- **Отключить точную INT8-специализацию:** задайте `KREA2_SM75_INT8_DISABLE=1` перед запуском ComfyUI.
- **Полностью отключить (штатный ComfyUI):** создайте пустой файл `DISABLED` в папке расширения или задайте `KREA2_SM75_DISABLE=1`, затем перезапустите сервер.

### Статус ComfyUI Manager и Registry

Добавленные файлы упаковки:

- `pyproject.toml` (PEP 621 + метаданные `[tool.comfy]`; перед `comfy node publish` раскомментируйте и укажите ваш `PublisherId` с `registry.comfy.org`).
- `requirements.txt` (намеренно пуст, чтобы не трогать установленные в ComfyUI версии `torch` и `comfy-kitchen`).
- `install.py` (автоматически запускает `build.py`, если доступны SM75, `torch 2.13.0+cu130`, `nvcc` и MSVC/`cl` на Windows; иначе печатает инструкцию и завершается с кодом `0`).

Для установки через **ComfyUI Manager → Install via Git URL** вставьте `https://github.com/Lotargo/ComfyUI-Krea2-SM75`. Готовых бинарников пока нет, поэтому на Windows без активного VS 2022 Developer окружения потом нужно вручную выполнить `python build.py --cutlass cutlass`.

Что осталось для публикации в публичном Comfy Registry:

1. Указать зарегистрированный `PublisherId` в `pyproject.toml`.
2. При желании прикладывать готовые бинарники для Windows/Linux в GitHub Releases.
3. Решить по формату: оставить автопатч при старте (`NODE_CLASS_MAPPINGS = {}`) или добавить явную opt-in ноду (по аналогии с `WanExactSM75` в репозитории лаборатории).

## Совместимость

Расширение проверяет **жёстко зафиксированные версии**. При любом расхождении оно пишет предупреждение в лог и оставляет штатный путь ComfyUI:

- **GPU:** NVIDIA Turing, compute capability **7.5**, внимание в FP16.
- **ОС:** Windows x64 или Linux x86_64.
- **PyTorch:** `2.13.0+cu130` (точная проверка в `__init__.py`, `block_patch.py` и `int8_patch.py`).
- **comfy-kitchen:** `0.2.42` или `0.2.45` (точная проверка).
- **ComfyUI:** `0.47.3` (`e99239b`) или `0.50.0` с `DynamicVRAM` (`comfy-aimdo 0.6.2`; проверка SHA-256 файлов `comfy/ldm/krea2/model.py`, `comfy/ldm/flux/math.py` и `comfy/ldm/modules/attention.py`).
- **Формы:** Krea 2 с 48 головами запросов, 12 головами K/V, размерностью головы 128, размером пакета 1, длиной последовательности **2048–12288** и поддерживаемой маской референса.

На первой подходящей форме, устройстве и типе маски внимание и операции блоков сверяются с PyTorch на точное совпадение. Неподдерживаемые вызовы и расхождения откатываются на штатный PyTorch.

Совпадение пикселей означает идентичный декодированный RGB со штатным ComfyUI **при тех же весах, графе и сиде**. Влияние квантования самих весов разобрано отдельно в [SM75 Quant Lab](https://github.com/Lotargo/sm75-quant-lab/blob/main/README.ru.md#шаг-2-квантовать-напрямую-из-самого-чистого-исходника).

## Готовые workflow

Оба графа содержат по девять **стандартных** нод ComfyUI (без кастомных нод), фиксированный сид, 8 шагов Euler/simple, CFG 1 и латент `896 × 1152`. Для запуска нужны сконвертированные веса из SM75 Quant Lab.

| Workflow | Токенов в позитивном промпте | Seed |
|---|---:|---:|
| [Krea 2 W4A4](workflows/krea2-w4a4.json) | 42 | 27001 |
| [Krea 2 W4A4, длинный промпт](workflows/krea2-w4a4-long.json) | 638 | 27003 |

Ожидаемые файлы моделей:

| Каталог моделей ComfyUI | Ожидаемый файл |
|---|---|
| `models/diffusion_models/` | `Krea2Turbo18plusv4-W4A4-ConvRot-from-F32.safetensors` |
| `models/text_encoders/` | `qwen3vl_4b-INT8-ConvRot.safetensors` |
| `models/vae/` | `qwen_image_vae.safetensors` |

Исходный чекпойнт диффузии берётся у автора модели, а [исходный текстовый энкодер](https://huggingface.co/Comfy-Org/Krea-2/blob/main/text_encoders/qwen3vl_4b_fp8_scaled.safetensors) и [Qwen Image VAE](https://huggingface.co/Comfy-Org/Krea-2/tree/main/vae) - из дистрибутива Krea 2. Сконвертируйте их локально через портативный **[Strata Forge](https://github.com/Lotargo/sm75-llm-lab/releases)** (скачайте `Strata-Forge-*-win64.zip` из Releases, клонировать `sm75-llm-lab` не нужно; можно через GUI `Strata Forge.exe` или через CLI `strata-forge.exe`):

```powershell
.\strata-forge.exe original-krea2.safetensors your_krea2-W4A4-ConvRot.safetensors --safetensors-format w4a4_convrot --device auto
.\strata-forge.exe qwen3vl_4b_fp8_scaled.safetensors qwen3vl_4b-INT8-ConvRot.safetensors --safetensors-format int8_convrot --device auto
```

Разместите полученные файлы в указанных папках (или выберите совместимые чекпойнт и энкодер в загрузчиках) со значением weight dtype по умолчанию. Веса в репозиторий не входят.

Оба графа были экспортированы, повторно импортированы и отрендерены в ComfyUI 0.47.3; RGB-хеши точно совпали со штатными эталонами. [Проверка workflow](workflows/verification.json).

## Что именно делает расширение

Этот репозиторий является runtime-частью [SM75 Quant Lab](https://github.com/Lotargo/sm75-quant-lab/blob/main/README.ru.md). Ускорение складывается из двух отдельных этапов:

- **Конвертация весов (в SM75 Quant Lab):** прямая конвертация BF16/F32 -> нативные INT8 и W4A4 ConvRot поверх примитивов comfy-kitchen, с проверками ошибки реконструкции и целостности тензоров. На Moody v4 прямой переход BF16 -> INT8 снизил относительную L2-ошибку весов с `3,7475%` (ранний маршрут из FP8) до `0,8998%`; прямой BF16 -> W4A4 улучшил L2-ошибку с `17,088%` до `16,541%` относительно промежуточного маршрута через INT8.
- **Специализация CUDA (этот репозиторий):** групповое FP16-внимание без лишних копий K/V, совмещённые Q/K RMSNorm + RoPE + гейтинг внимания, а также совмещённые нормализация, модуляция и остаточные операции блоков с сохранением промежуточных округлений FP16.

Историческая медиана Moody v4 (49,425 с) взята по 12 заданиям в двух архивных сессиях на исходном чекпойнте (настройки отдельных графов не сохранились). В контролируемой серии Turbo v4 до анлока драйвера (896 × 1152, 8 шагов, CFG 1, одинаковые сиды):

| Формат весов | Размер файла, ГБ | Медиана прогретой генерации |
|---|---:|---:|
| Исходник с маркировкой FP16* | 24,98 | 43,67 с |
| Наш INT8 ConvRot | 13,79 | 24,00 с |
| Наш W4A4 ConvRot | 7,54 | **16,66 с** |

*\*Содержит 0,665 ГБ тензоров FP8. INT8 в этой ранней серии получен из Q8_CR переупаковкой без повторного квантования, W4A4 сконвертирован напрямую из F32. Конвертация и нативное исполнение сократили время на 45,0% (INT8) и 61,9% (W4A4).* [Парный отчёт квантования](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-pre-unlock-20261220-report.ru.md) · [История конвертации и переупаковки](https://github.com/Lotargo/sm75-quant-lab/blob/main/docs/history.ru.md#keeping-the-same-int8-weights-in-safetensors).

![Портретное сравнение Moody Krea 2 v4, seed 26001: INT8 ConvRot, W4A4 через FP8/INT8 и W4A4 напрямую из BF16](benchmarks/images/portrait-moody-v4-seed26001.png)

![Портретное сравнение Krea 2 Turbo 18plus v4, seed 26000: исходник F32, INT8 ConvRot и W4A4 ConvRot](benchmarks/images/portrait-turbo-v4-seed26000.png)

На крупных портретах **F32**, **INT8** и **W4A4** почти точно держат лицо, позу и кадрирование (у W4A4 чуть мягче кожа/веснушки и немного сдвинут фон). На более широких сценах вроде станции ниже W4A4 может заметнее сдвигать геометрию, тогда как INT8 остаётся близок к BF16/FP8.

> **Практический ориентир:** на проверенных сценах `W4A4` хорошо подходит для быстрой работы с персонажами и задач, где не критична строгая жёсткая геометрия; когда важны архитектура, перспектива и мелкие детали предметов, безопаснее `INT8`. Проверяйте оба формата на своих сидах. Сам подход (нативный ConvRot + прямая конвертация + точные SM75-ядра) универсален, но эти публичные скрипты и ядра ограничены проверенными формами Krea 2.

## Сравнение с Turing Utils

Прямое сравнение с [ComfyUI Turing Utils](https://github.com/wjie98/comfyui-turing-utils/blob/0b5218fb38ea533bff02658c267ca69273e0cec2/README.md) (`0b5218f`, пакет ядер `0.48.0` под SM75) на одной RTX 2070 Super при одинаковых W4A4-весах, энкодере, промптах, сидах и параметрах сэмплирования. Штатный ComfyUI и Krea2-SM75 используют обычный загрузчик, Turing Utils использует свой загрузчик ConvRot с `force_int8_gemm=false`.

### Moody v4 | 896 × 1152

| Режим | Медиана прогретой генерации | Точное RGB |
|---|---:|---:|
| Нативный ComfyUI, наши W4A4 | 16,447 с | Эталон |
| **Krea2-SM75** | **13,889 с** | **3/3** |
| Turing Utils W8A8 | 13,427 с | 0/3 |
| Turing Utils Sage | 13,775 с | 0/3 |
| Turing Utils SDPA | 16,477 с | 3/3 |

![Парные изображения Moody v4 с seed 27001](benchmarks/images/moody-1mp-seed27001.png)

Krea2-SM75 сократил время на 15,55% относительно нативного исполнения. W8A8 оказался на 0,462 с быстрее, но изменил композицию и детали в каждом парном кадре.

### Масштабирование по разрешению

| Разрешение | Нативный ComfyUI | Krea2-SM75 | Turing W8A8 |
|---|---:|---:|---:|
| 896 × 1152 | 16,447 с | 13,889 с | 13,427 с |
| 1232 × 1632 | 41,544 с | 35,270 с | 29,198 с |
| 1504 × 2000 | 77,900 с | 65,324 с | 49,662 с |

![Сравнение времени и масштабирования по разрешению](benchmarks/images/moody-timing.png)

Строка 1 МП содержит медианы трёх прогретых прогонов, для больших разрешений выполнен один парный прогретый замер. Krea2-SM75 сохранил штатный RGB на всех трёх разрешениях. [Сравнение на 3 МП](benchmarks/images/moody-3mp-seed27001.png).

### Длинный промпт | Turbo v4, 638 токенов текста

| Режим | Медиана прогретой генерации | Точное RGB | Медианный SSIM |
|---|---:|---:|---:|
| Нативный ComfyUI, наши W4A4 | 19,841 с | Эталон | 1,000 |
| **Krea2-SM75** | **16,963 с** | **3/3** | **1,000** |
| Turing Utils W8A8 | 15,825 с | 0/3 | 0,553 |
| Turing Utils Sage | 16,323 с | 0/3 | 0,476 |
| Turing Utils SDPA | 20,147 с | 3/3 | 1,000 |

![Сравнение изображения с длинным промптом, seed 27003](benchmarks/images/turbo-long-seed27003.png)

Оба режима W8A8 и Sage отработали своими ядрами на текстовой последовательности в 638 токенов и совместной в 4670 токенов. В короткой серии Turbo (42 токена) вызов текстового внимания W8A8 откатился на стандартный путь, так как 42 ниже минимума split-attention (64 токена). На двух общих сидах выигрыш W8A8 над Krea2-SM75 вырос с **0,453 с до 1,111 с**, а его медианный SSIM к штатному изображению снизился с `0,688` до `0,574`. Krea2-SM75 сохранил точный RGB.

![Время и сходство с эталоном на 42 и 638 токенах текста](benchmarks/images/turbo-prompt-length.png)

[Короткий промпт Turbo](benchmarks/images/turbo-short-seed27001.png) · Полноразмерные PNG для seed 27003 ([нативный](examples/long-638/stock.png), [Krea2-SM75](examples/long-638/krea2-sm75.png), [W8A8](examples/long-638/turing-w8a8.png), [Sage](examples/long-638/turing-sage.png), [SDPA](examples/long-638/turing-sdpa.png)) · [Полный отчёт по сидам (61 задание, 42 прогретых)](benchmarks/comparison.md) · [Структурированные данные](benchmarks/turing-utils-comparison.json).

## Облачная проверка

Воспроизведено на двух независимых Tesla T4 (Colab и Kaggle) при одинаковых весах, графе, промпте и сиде в каждой паре. Все **44/44 парные генерации на T4 совпали по RGB** со штатным исполнением, включая первые запуски и тест с точным энкодером ноутбука.

Медианы прогретых заданий официального Turbo при 896 × 1152, 8 шагов:

| GPU и серия | Опубликованный FP8 scaled (с) | Наш INT8, нативный → SM75 (с) | Наш W4A4, нативный → SM75 (с) |
|---|---:|---:|---:|
| Colab T4 | 56,042 | 41,908 → 37,142 | 27,883 → **21,702** |
| Kaggle T4, первая серия форматов | 54,994 | 41,007 | 27,081 |
| Kaggle T4, повтор после исправления загрузки | нет замера | 42,078 → 37,447 | 25,955 → **22,683** |
| Colab L4, нативный Ada | 16,804 | 13,431 | **9,805** |

На Colab T4 конвертация с нативным исполнением сэкономила 28,1584 с, а дополнительные CUDA-ядра сэкономили ещё 6,1816 с (итого −61,28%; 82% экономии пришлось на конвертацию и нативное исполнение). На L4 отдельный замер нативного BF16 дал 20,374 с.

| Наш W4A4 из официального Turbo | Colab, нативный → SM75 | Kaggle, исправленная серия нативный → SM75 |
|---|---:|---:|
| 896 × 1152 | 27,883 → **21,702 с** | 25,955 → **22,683 с** |
| 1232 × 1632 | 68,323 → **55,951 с** | 69,101 → **55,492 с** |
| 1504 × 2000 | 124,809 → **99,041 с** | 124,853 → **98,551 с** |

![Официальный Krea 2 Turbo на Colab T4 с одним сидом и разными форматами весов](benchmarks/images/cloud-krea2-quality-seed27001.png)

| Наш точный Turbo18plus v4 W4A4 | Colab T4, нативный → SM75 | Kaggle T4, нативный → SM75 | Colab L4, нативный Ada |
|---|---:|---:|---:|
| 896 × 1152 | 25,806 → **21,697 с** | 25,890 → **21,736 с** | 9,879 с |
| 1248 × 1600 | 67,102 → **55,316 с** | 66,698 → **54,296 с** | 23,493 с |
| 1536 × 1952 | 123,787 → **97,101 с** | 121,816 → **95,267 с** | 39,326 с |

На 1 МП приведены медианы трёх прогретых кадров, для больших разрешений по одному парному замеру. Между разными GPU хеши RGB различались даже при одинаковых файлах весов, а внутри каждого T4 расширение сохранило точный RGB. Полноразмерные PNG 896 × 1152 с Colab T4 для seed 26011 ([штатный](examples/cloud-t4-26011/stock.png), [Krea2-SM75](examples/cloud-t4-26011/krea2-sm75.png)) оба имеют RGB SHA-256 `8bc64c933f10959961c8f2639caca863a61d98d50a104ea8962b276f10d7d2ae`.

[Изображения точного v4 на T4](benchmarks/images/cloud-turbo-v4-quality-seed26011.png) · [Точный локальный пайплайн на ноутбуке и T4](benchmarks/images/local-kaggle-exact-pipeline.png) · [Официальный Turbo на L4](benchmarks/images/cloud-l4-krea2-quality-seed27001.png) · [Точный v4 на L4](benchmarks/images/cloud-l4-turbo-v4-quality-seed26011.png) · [Полный облачный отчёт](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/cloud-validation-20261221.ru.md) · [Облачные данные](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/cloud-validation.json) · [Воспроизведение в облаке](https://github.com/Lotargo/sm75-quant-lab/blob/main/docs/reproduce.ru.md#повторение-облачной-серии).

## Ранние замеры внимания

<details>
<summary>Парные серии Turbo v4, Moody v4 и Edit</summary>

В ранней серии Turbo v4 использовались наши веса W4A4 с прежними ядрами нормализации и остаточных связей с обеих сторон. В замерах внимания на Moody v4 те прежние ядра были отключены с обеих сторон.

| Граф | Контроль (с) | SM75 (с) | Сокращение времени |
|---|---:|---:|---:|
| Turbo 896 × 1152 | 15,249 | 13,975 | 8,4% |
| Turbo 1248 × 1600 | 39,107 | 35,100 | 10,2% |
| Turbo 1536 × 1952 | 72,840 | 64,165 | 11,9% |
| Moody v4 W4A4, 896 × 1152 | 16,447 | 15,701 | 4,5% |
| Moody v4 W4A4 Edit | 70,512 | 60,652 | 14,0% |

Первая строка Turbo содержит медианы трёх прогретых пар, остальные строки относятся к одной паре каждая. Все изображения и проверенные промежуточные тензоры DiT совпали. [Отчёт Turbo](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-exact-attention-sm75-20261221.ru.md) · [Отчёт Moody и Edit](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-moody-sm75-20261221.ru.md).

</details>

## Связанные репозитории

- [ComfyUI-Krea2-Fast-SM75](https://github.com/Lotargo/ComfyUI-Krea2-Fast-SM75/blob/main/README.ru.md) - подключаемая нода ускорения (`Krea2 Fast (SM75)`) и универсальный граф `Krea2_SM75_Master.json` для максимальной скорости за счёт контролируемой аппроксимации (`auto` INT8 attention, zero-prefetch кэширование шагов, кэш `TextFusion`, `cfg_fast` и fused W4A4/INT8 CUDA-ядра), вынесенная отдельно от этого RGB-идентичного ядра.
- [ComfyUI-INT8-CLIP-SM75](https://github.com/Lotargo/ComfyUI-INT8-CLIP-SM75/blob/main/README.ru.md) - опциональная нода `INT8 CLIP Fast (SM75)`, ускоряющая ConvRot256 INT8 текстовые/VL энкодеры (например, Qwen3-VL-4B INT8) в 2.5x-3.4x через SM75 W8A16 WMMA.
- [Strata Forge (релизы SM75 LLM Lab)](https://github.com/Lotargo/sm75-llm-lab/releases) - портативный Windows GUI и CLI конвертер (`Strata-Forge-*-win64.zip`, исходники в [`dense_converter/`](https://github.com/Lotargo/sm75-llm-lab/blob/main/dense_converter/README.ru.md)) для нативных ComfyUI `ConvRot INT8`/`W4A4`, прямого `Qwen3-VL` (`BF16`/`FP8` -> `INT8`) и впекания `LoRA` в FP32 (плюс `GGUF` для LLM). *(Для ComfyUI нужен только релиз **Strata Forge**; **Strata Studio** относится к движку Strata для LLM.)*
- [sm75-quant-lab](https://github.com/Lotargo/sm75-quant-lab/blob/main/README.ru.md) - публичные бенчмарки, исследовательские скрипты и облачная проверка. Отдельный приближённый стек для максимальной скорости (не смешивается с этим побайтно точным эталоном) описан в [отчёте быстрого стека SM75](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-fast-sm75-20261224.ru.md).

Примечание: `ComfyUI-Krea2-SM75` проверяет `comfy-kitchen` `0.2.42` или `0.2.45` для своего runtime-окружения ComfyUI.

[Apache-2.0](LICENSE) · [Авторы и зависимости](NOTICE.md)
