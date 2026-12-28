# Future-KL Lab — finalToday

پروژهٔ کامل و از-صفر (فرانت‌اند + بک‌اند + موتور محاسباتی) برای آزمایشگاه **Future-KL**:
اندازه‌گیری واقعی اهمیت علّی توکن‌ها با پروتکل **فقط‌حذف (remove)** و مقایسه با **۲۵ سیاست رسمی حذف
حافظهٔ KV**، روی مدل‌های از-صفر Qwen3 و Gemma3 (مطابق کدهای rasbt).

این پروژه حاصل ترکیب بهترین تجربه‌های UI/UX پروژهٔ `myTest` (دوزبانه RTL، دسترس‌پذیری کوررنگی،
واژه‌نامه، داشبوردهای غنی، مدیریت مدل/دیتاست) با موتور واقعی و بک‌اند تمیز `fk_scratch/futurekl`
است؛ با این تفاوت مهم که **هیچ عدد یا نتیجه‌ای شبیه‌سازی یا ساختگی نیست**: همهٔ اعداد از اجرای
واقعی مدل‌های از-صفر روی GPU/CPU به دست می‌آیند.

---

## ۱. قابلیت‌ها

| بخش | امکانات |
| --- | --- |
| **آزمایشگاه داور (Playground)** | اجرای واقعی Future-KL با حذف تک‌توکن، نمایش Importance روی توکن‌ها، نقشهٔ حرارتی KL[i,k]، نمودار اهمیت، ادامهٔ مرجع حریصانه، جزئیات هر توکن، خروجی JSON |
| **مقایسهٔ ۲۵ روش (Benchmark)** | اجرای هم‌زمان داور و هر ۲۵ سیاست روی توجه و Q/K واقعی مدل، نمودار پراکندگی ρ/آسیب، جدول مرتب‌شدنی و فیلترشدنی، جزئیات هر روش از کاتالوگ رسمی، نمایش نمرهٔ روش روی توکن‌ها، خروجی CSV |
| **معماری و حافظه (Architecture)** | مشخصات کامل مدل‌های از-صفر، نقشهٔ لایه‌های sliding/full، محاسبه‌گر واقعی حافظهٔ KV با احتساب GQA/MQA، دقت ذخیره‌سازی و پنجرهٔ لغزان، مقایسهٔ مدل‌ها |
| **یافته‌های چهار مدل (Findings)** | نمایش نتایج ذخیره‌شدهٔ چهار مدل (F3، X1، X2، X8، X9 و ماتریس روش‌ها) + رندر کامل گزارش فارسی بازسازی پاک |
| **تاریخچه (History)** | فهرست اجراهای ذخیره‌شده روی دیسک، مشاهدهٔ نتیجه، لغو اجرای در حال انجام، حذف، به‌روزرسانی خودکار |
| **راهنما و واژه‌نامه (Guide)** | تعریف ریاضی Future-KL، پروتکل فقط‌حذف، تعریف شاخص‌ها، خانواده‌های ۲۵ روش، واژه‌نامهٔ دوزبانه، محدودیت‌های علمی |
| **دسترس‌پذیری** | پالت‌های استاندارد/Okabe-Ito/آبی-زرد/تک‌رنگ، نمادهای ✓ ✗ ★، کنتراست بالا، کاهش انیمیشن، شبیه‌ساز دید رنگی، زبان فارسی/انگلیسی با RTL/LTR، پرش به محتوا، برچسب‌های ARIA |
| **بک‌اند** | FastAPI + Pydantic v2، صف کار تک‌کارگری با اولویت FIFO، پیشرفت زنده از طریق SSE، لغو اجرا، کش نتیجه بر اساس هش درخواست، ذخیره‌سازی JSON روی دیسک، محدودیت‌های ورودی، CORS، لاگ ساختاریافته، سرو کردن فرانت‌اند ساخته‌شده |
| **موتور محاسباتی** | مدل‌های از-صفر Qwen3/Gemma3/GPT2 با برابری دقیق با HuggingFace (اختلاف لاجیت ۰٫۰)، کش بهینه به سبک `gpt_with_kv_cache_optimized.py`، داور فقط‌حذف، ۲۵ روش رسمی، سنجش آسیب حذفی |

---

## ۲. معماری

```mermaid
flowchart LR
  subgraph Browser["Frontend (React 19 + Vite 8 + Tailwind 4)"]
    UI[Playground / Benchmark / Architecture / Findings / History / Guide]
    CTX[AppContext: i18n + a11y + models + toasts]
    HOOK[useRunJob: SSE + polling fallback]
  end
  subgraph Server["Backend (FastAPI)"]
    API[Routers: catalog + runs]
    JOBS[JobManager: FIFO worker, cancel, cache, JSON persistence]
    ENG[engine_service: prompt → continuation → remove oracle → 25 methods → remove damage]
  end
  subgraph Engine["Clean-room engine (backend/app/engine)"]
    MOD[models_scratch.py + kv_cache.py + generation.py]
    ORA[oracle.py (remove_gap only)]
    MET[methods.py + kv_methods/ (25 policies)]
  end
  UI --> CTX --> HOOK -->|POST /api/runs| API
  HOOK -->|GET /events (SSE)| API
  API --> JOBS --> ENG --> MOD & ORA & MET
  API -->|/api/findings| DATA[(data/findings: CSV+JSON+MD)]
```

- **فرانت‌اند** (`frontend/`): React 19، TypeScript صریح (`strict` + `noUnusedLocals`)، Vite 8،
  Tailwind 4، `recharts` برای نمودارها، `lucide-react` برای آیکون‌ها، `react-markdown` برای گزارش.
  همهٔ صفحات هم‌زمان mount می‌شوند تا با جابه‌جایی تب نتیجه از دست نرود.
- **بک‌اند** (`backend/`): FastAPI با ماژول‌های `config`/`registry`/`schemas`/`routers`/`services`/`engine`.
  - `services/job_manager.py`: صف کار، پیشرفت، لغو، کش، ذخیره‌سازی.
  - `services/engine_service.py`: خط لولهٔ کامل اندازه‌گیری و ساخت خروجی JSON.
  - `services/model_registry.py`: کش مدل و توکنایزر (LRU، بارگذاری از کش محلی HF).
  - `services/dataset_store.py`: مجموعهٔ ۹۰ آیتمی رساله.
  - `services/findings_service.py`: نتایج ذخیره‌شدهٔ چهار مدل.
  - `engine/`: کدهای تمیز و بدون وابستگی به HuggingFace (به‌جز بارگذاری وزن/توکنایزر) مطابق
    `rasbt/LLMs-from-scratch` و `rasbt/reasoning-from-scratch`.

### پروتکل علمی (فقط‌حذف)

- مداخلهٔ یگانه: `remove_gap` = حذف فیزیکی یک توکن از پرسش با نگه‌داشتن **شناسه‌های اصلی جایگاه RoPE**
  (ایجاد پرش جایگاه). هیچ‌کدام از `evict`، `zero`، `neutral` یا `swap` استفاده نمی‌شوند.
- `imp(t_i) = Σ_{k=0}^{m_eff−1} KL( p(·|P, Y_{<k}) ‖ p(·|P∖{t_i}, Y_{<k}) )` با KL کامل واژگان.
- `Y` ادامهٔ مرجع حریصانهٔ مدل روی کل پرسش است؛ EOS جمع را در `m_eff` قطع می‌کند.
- `SINK=4` توکن آغازین همیشه نگه‌داشته می‌شوند؛ سهمیه `K = round(frac × N)` است.
- آسیب هر روش KV نیز با **حذف فیزیکی** توکن‌های خارج از مجموعهٔ روش اندازه‌گیری می‌شود.

---

## ۳. نصب و اجرا

### پیش‌نیازها

- پایتون ۳٫۱۰+ با `torch`، `transformers`، `huggingface_hub` (برای بارگذاری وزن مدل‌ها)
- Node.js 20+ و npm
- مدل‌های کش‌شدهٔ محلی (یا `HF_TOKEN` و اینترنت برای دانلود):
  `Qwen/Qwen3-0.6B`، `Qwen/Qwen3-1.7B`، `google/gemma-3-270m`، `google/gemma-3-1b-pt`
- GPU با حدود ۴–۸ گیگابایت آزاد توصیه می‌شود؛ روی CPU هم با `FINAL_TODAY_DEVICE=cpu` کار می‌کند (کندتر).

### سریع (توسعه)

```bash
# ۱) بک‌اند
cd finalToday/backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES=0        # اختیاری
./run.sh --reload                    # http://localhost:8010  (docs: /api/docs)

# ۲) فرانت‌اند (ترمینال دیگر)
cd finalToday/frontend
npm install
npm run dev                          # http://localhost:5173  (پروکسی /api به :8010)
```

> در این ماشین می‌توانید بدون ساخت venv جدید از محیط آماده استفاده کنید:
> `PYTHON=/home/arahnema/sources/dr/futurekl/backend/.venv/bin/python ./run.sh`
> (اسکریپت `run.sh` خودش این محیط را در صورت وجود پیدا می‌کند.)

###production (یک سرور، یک پورت)

```bash
cd finalToday/frontend && npm run build      # خروجی در frontend/dist
cd ../backend && ./run.sh                    # http://localhost:8010  (API + UI روی یک پورت)
```

### Makefile

```bash
make frontend-install    # npm install
make build               # tsc --noEmit + vite build
make dev-backend         # uvicorn --reload
make dev-frontend        # vite dev
make serve               # سرو نسخهٔ build شده + API
make test                # pytest (۹ تست)
make test-frontend       # tsc --noEmit
```

### متغیرهای محیطی

| متغیر | پیش‌فرض | توضیح |
| --- | --- | --- |
| `FINAL_TODAY_DEVICE` | `auto` | `cpu` / `cuda:0` / `cuda:1` |
| `FINAL_TODAY_MAX_MODEL_CACHE` | `1` | تعداد مدل بارگذاری‌شدهٔ هم‌زمان |
| `FINAL_TODAY_CORS_ORIGINS` | localhost:5173/4173 | مبدأهای مجاز CORS (با کاما) |
| `FINAL_TODAY_MAX_PROMPT_TOKENS` | `512` | سقف توکن ورودی |
| `FINAL_TODAY_RUNS_DIR` | `backend/data/runs` | پوشهٔ ذخیره‌سازی اجراها |
| `HF_TOKEN` | — | توکن اختیاری HuggingFace برای دانلود مدل |
| `VITE_API_URL` | خالی (هم‌مبدأ) | آدرس API در build فرانت‌اند |
| `VITE_API_PROXY` | `http://127.0.0.1:8010` | مقصد پروکسی `/api` در حالت dev |

---

## ۴. API

مستندات تعاملی: `GET /api/docs` (Swagger) و `/api/redoc`.

| متد | مسیر | توضیح |
| --- | --- | --- |
| GET | `/api/health` | وضعیت سرور، دستگاه، مدل‌های کش/بارگذاری‌شده |
| GET | `/api/config` | محدودیت‌ها و ثابت‌های پروتکل |
| GET | `/api/models` | فهرست ۴ مدل با مشخصات معماری و وضعیت کش/بارگذاری |
| POST | `/api/models/unload?model_id=` | خالی‌کردن حافظهٔ مدل (اختیاری برای یک مدل) |
| GET | `/api/methods` | کاتالوگ ۲۵ روش (خانواده، توضیح رسمی، منبع) |
| GET | `/api/datasets` | فهرست ۹۰ آیتم مجموعهٔ رساله + دسته‌ها |
| GET | `/api/datasets/{id}` | متن کامل یک آیتم |
| GET | `/api/findings` | نتایج ذخیره‌شدهٔ چهار مدل + گزارش markdown |
| POST | `/api/runs` | ساخت اجرای جدید (`oracle` یا `methods`) |
| GET | `/api/runs?limit=` | فهرست اجراها |
| GET | `/api/runs/{id}` | وضعیت/نتیجهٔ کامل یک اجرا |
| GET | `/api/runs/{id}/events` | جریان زندهٔ پیشرفت (SSE: `progress` و `final`) |
| POST | `/api/runs/{id}/cancel` | لغو اجرای در صف یا در حال اجرا |
| DELETE | `/api/runs/{id}` | حذف اجرای پایان‌یافته (یا درخواست لغو برای در حال اجرا) |

### نمونه

```bash
curl -s -X POST http://localhost:8010/api/runs \
  -H 'Content-Type: application/json' \
  -d '{
    "task": "methods",
    "model_id": "Qwen/Qwen3-0.6B",
    "dataset_idx": 63,
    "m": 12,
    "frac": 0.2,
    "sink": 4,
    "max_tokens": 384,
    "batch_units": 16
  }'
# → {"id":"...","status":"queued","reused":false,"poll_url":"/api/runs/...","events_url":"/api/runs/.../events"}
```

نمونهٔ خروجی `POST` شامل: `protocol`، `model`، `prompt`، `tokens[]` (اهمیت/رتبه/نرمال‌شده/نگه‌داشته)،
`continuation`، `oracle` (شامل ماتریس `diffs`)، و در حالت `methods` آرایهٔ `methods[]` با
`spearman`, `kendall`, `recall_at_k`, `jaccard`, `delta_nll`, `kl_remove`, `scores`, `keep`.

ویژگی‌های بک‌اند: اعتبارسنجی سخت‌گیرانه (Pydantic + allowlist مدل + محدودهٔ پارامترها)، صف
تک‌کارگری برای جلوگیری از رقابت روی GPU، کش نتیجه برای درخواست‌های یکسان، لغو با بررسی در
`progress`، ذخیره‌سازی اتمی JSON، خطاهای قابل‌خواندن، و سرو SPA با fallback.

---

## ۵. تست‌ها

```bash
cd backend && pytest tests -q
# 9 passed: catalog، validation، job lifecycle/cache/SSE/cancel با worker جعلی،
#           و تست‌های CPU موتور روی Qwen3 کوچک تصادفی (داور حذف، نرمال‌ها، ۶ روش)

cd frontend && npm run lint   # tsc --noEmit با strict
cd frontend && npm run build  # tsc + vite build
```

آزمون‌های صحت علمی (از `fk_scratch` که موتور آن به این پروژه منتقل شده):
برابری لاجیت/کش با HuggingFace در حد `0.0`، برابری داور حذف با حلقهٔ کند مستقل در حد `1e-5`،
برابری با `run_remove` قدیم در حد `6e-8`؛ جزئیات در گزارش فارسی تب «یافته‌ها».

---

## ۶. ساختار پوشه

```text
finalToday/
├── README.md
├── Makefile
├── .gitignore
├── backend/
│   ├── requirements.txt
│   ├── run.sh
│   ├── .env.example
│   ├── data/
│   │   ├── test_set.jsonl              # ۹۰ آیتم مجموعهٔ رساله
│   │   ├── findings/                   # CSV/JSON/MD نتایج چهار مدل
│   │   └── runs/                       # اجراهای ذخیره‌شده (ساخته می‌شود)
│   ├── tests/
│   │   ├── conftest.py
│   │   ├── test_api.py
│   │   └── test_engine_unit.py
│   └── app/
│       ├── main.py                     # FastAPI + CORS + static SPA
│       ├── config.py                   # pydantic-settings
│       ├── registry.py                 # مدل‌ها، گروه‌بندی ۲۵ روش
│       ├── schemas.py                  # قراردادهای Pydantic
│       ├── routers/
│       │   ├── catalog.py
│       │   └── runs.py
│       ├── services/
│       │   ├── model_registry.py
│       │   ├── dataset_store.py
│       │   ├── job_manager.py
│       │   ├── engine_service.py
│       │   └── findings_service.py
│       └── engine/                     # موتور از-صفر rasbt-style
│           ├── kv_cache.py
│           ├── generation.py
│           ├── models_scratch.py
│           ├── oracle.py               # فقط remove_gap (+ remove_compact کنترلی)
│           ├── methods.py              # هارنس ۲۵ روش + آسیب حذفی
│           └── kv_methods/             # ۲۵ پیاده‌سازی رسمی
└── frontend/
    ├── package.json
    ├── vite.config.ts
    ├── tsconfig.json
    ├── index.html
    ├── .env.example
    ├── public/favicon.svg
    └── src/
        ├── main.tsx / App.tsx / index.css
        ├── types.ts / i18n.ts
        ├── context/AppContext.tsx
        ├── hooks/useRunJob.ts
        ├── lib/{api,a11y,format}.ts
        ├── data/glossary.ts
        ├── components/{Header,ConfigPanel,TokenView,ui}.tsx
        └── pages/{Playground,Benchmark,Architecture,Findings,History,Guide}Page.tsx
```

---

## ۷. چه چیزی از `myTest` آمد و چه چیزی بهبود یافت؟

**از `myTest` (بهترین‌ها):**
- ساختار تب‌محور غنی با هدر چسبان و برچسب‌های وضعیت
- تم تیرهٔ slate + فونت Vazirmatn + RTL کامل + دوزبانگی
- دسترس‌پذیری کوررنگی: پالت Okabe-Ito، نمادهای صریح، شبیه‌ساز SVG، کنتراست بالا
- واژه‌نامهٔ تعاملی و توضیح مفاهیم، مدیریت مدل/دیتاست، نمای «یافته‌ها» و گزارش
- کارت‌های آماری، نمودارهای Recharts، خروجی گزارش

**ایرادهای `myTest` که رفع شد:**
- `futureKlEngine.ts` اهمیت‌ها را با فرمول‌های ساختگی (`sin/cos`, ثابت‌های دستی) تولید می‌کرد و
  «۲۲ روش» فقط مجموعه‌های نگه‌داشتهٔ هیوریستیک بودند، نه الگوریتم‌های واقعی → در `finalToday`
  همه‌چیز روی مدل و توجه/Q/K واقعی محاسبه می‌شود.
- بک‌اند واقعی وجود نداشت (فراخوانی مستقیم HF از مرورگر + داده‌های نمونهٔ هاردکد) → FastAPI
  با صف کار، SSE، کش، ذخیره‌سازی و اعتبارسنجی اضافه شد.
- مداخله‌های ناهمگون (`evict`/`remove`/`zero` هم‌زمان) → پروتکل واحد فقط‌حذف.
- وضعیت مدل‌ها/دیتاست‌ها فقط در localStorage کاربر بود → منبع واحد سرور + کش مدل + محدودیت‌ها.
- تایپ‌ها و متغیرهای بدون استفاده/پایپ‌لاین تست نبود → TypeScript strict، تست‌های pytest و build.

**بهبودهای تازه:**
- پیشرفت زندهٔ کار با SSE و fallback خودکار به polling
- کش نتیجه بر اساس هش درخواست (تکرار اجرا آنی است)
- لغو واقعی کار در حال اجرا (بررسی در callback هر batch/لایه)
- محاسبه‌گر KV با احتساب پنجرهٔ لغزان Gemma3 و نسبت GQA/MQA
- نمایش هم‌زمان مجموعهٔ نگه‌داشتهٔ روش و داور روی توکن‌ها (اختلاف‌ها با رنگ هشدار)
- جست‌وجو/فیلتر/مرتب‌سازی در جدول روش‌ها و ماتریس چهار مدل
- صفحهٔ راهنما با فرمول‌ها، تعریف شاخص‌ها، خانواده‌ها و واژه‌نامهٔ دوزبانه

---

## ۸. محدودیت‌ها

- مدل‌ها به چهار چک‌پوینت کش‌شده محدودند (Qwen3-0.6B/1.7B، Gemma3-270M/1B-pt)؛ افزودن مدل
  جدید نیازمند پیاده‌سازی معماری در `engine/models_scratch.py` و ثبت در `registry.py` است.
- اجراها روی GPU تک‌کار می‌کنند (worker واحد) تا حافظهٔ مدل پایدار بماند.
- `m` پیش‌فرض ۱۲ است تا تعامل سریع باشد؛ برای بازتولید اعداد گزارش چهارمدلی از ۲۴ (با سقف ۳۸۴
  و frac=0.2) استفاده شود.
- نتایج ذخیره‌شدهٔ تب «یافته‌ها» از اجرای ۱۲ پرسش (دانهٔ ۱۱) روی چهار مدل آمده و بازهٔ اطمینان
  بوت‌استرپ ندارد؛ همان محدودیت‌های گزارش اصلی را دارد.

---

## ۹. اعتبار و مجوز

- مجموعهٔ داده: `backend/data/test_set.jsonl` (۹۰ آیتم) از پروژهٔ رسالهٔ Future-KL.
- کدهای مدل از-صفر الهام‌گرفته از `rasbt/LLMs-from-scratch` و `rasbt/reasoning-from-scratch` هستند
  (ساختار Qwen3 از `chC_main.ipynb`/`chD_main.ipynb`، Gemma3 از `ch05/12_gemma3`، کش بهینه از
  `ch04/03_kv-cache/gpt_with_kv_cache_optimized.py`).
- ۲۵ پیاده‌سازی روش KV همان پیاده‌سازی‌های مستندشدهٔ رساله هستند (هر فایل منبع مقاله را ذکر می‌کند).
- وزن‌های مدل‌ها تابع مجوز خود در HuggingFace هستند و در این مخزن توزیع نمی‌شوند.
