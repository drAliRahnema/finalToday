# پوشش پیاده‌سازی در برابر منابع درخواستی

این جدول نشان می‌دهد هر بخش از منابع `rasbt` و روش‌های `myTest` در `finalToday` کجا پیاده‌سازی یا آزموده شده است. «پوشش مرجع» به آزمون مستقیم کد نوت‌بوک/فایل مرجع روی وزن‌های کوچک تصادفی گفته می‌شود؛ «مدل محلی» یعنی وزن‌های واقعی آن شناسه در `/mnt/cephfs/.cache/huggingface/hub` کامل است. پوشش مرجع با اجرای استنتاج واقعی یکسان نیست.

## منابع Reasoning-from-scratch

| مرجع | پیاده‌سازی و آزمون | وضعیت وزن/استنتاج |
| --- | --- | --- |
| `chC/01_main-chapter-code/chC_main.ipynb` | `app/reference_reasoning.py` (تعریف Qwen3، برابری با وزن یکسان، پاک‌سازی کش) و `app/engine/models_scratch.py` | مدل‌های Qwen3-0.6B و 1.7B محلی؛ وزن‌های 4B و 4B-Base ناقص/دریافت‌نشده |
| `chD/chD_main.ipynb` | `reference_reasoning.py` (پیکربندی 4B و نگاشت وزن‌های tied/untied) و ثبت `Qwen/Qwen3-4B` و `Qwen/Qwen3-4B-Base` | فراداده و آزمون پیکربندی موفق؛ وزن کامل محلی نیست |

## منابع LLMs-from-scratch، فصل چهار

| فایل/نوت‌بوک | پیاده‌سازی و آزمون | یادداشت |
| --- | --- | --- |
| `ch04/03_kv-cache/gpt_with_kv_cache.py` | `reference_ch4.py`: اجرای مستقیم تعریف مرجع و مقایسهٔ کش/بدون کش | مرجع GPT؛ موتور اصلی روی `KVCache` مشترک پیاده شده است |
| `ch04/03_kv-cache/gpt_with_kv_cache_optimized.py` | `reference_ch4.py`: برابری حریصانه، بازنشانی و **آزمون مستقیم امتیازدهی حذف/۲۵ سیاست با وزن GPT یکسان** | `tests/test_protocol_v2.py` مسیر بدون کش را جداگانه می‌سنجد |
| `ch04/04_gqa/gpt_with_kv_mha.py` و `gpt_with_kv_gqa.py` | `reference_ch4.py` (هر دو فایل)؛ پیاده‌سازی GQA/MHA در `models_scratch.py` و `extra_models.py` (Llama، Qwen3) | مدل‌های Qwen3 محلی؛ Llama gated |
| `ch04/05_mla/gpt_with_kv_mha.py` و `gpt_with_kv_mla.py` | `reference_ch4.py` (اجرای مستقیم و آزمون کش) | MLA فقط به‌عنوان آزمون معماری مرجع/پژوهشی؛ مدل وزن‌دار HF برای آن در این پروژه ثبت نشده است |
| `ch04/06_swa/gpt_with_kv_mha.py` و `gpt_with_kv_swa.py` | `reference_ch4.py`؛ پنجرهٔ محلی در Gemma3/OLMo3/TinyAya/Gemma4 | Gemma3 و Gemma4 محلی |
| `ch04/07_moe/gpt_with_kv_ffn.py` و `gpt_with_kv_moe.py` | `reference_ch4.py` (با غیرفعال‌کردن فقط بررسی زمان CUDA در مرجع)؛ MoE واقعی در `extra_models.py` | Qwen3-MoE نیازمند دانلود ۵۶٫۹ GiB برای هر نسخه است |
| `ch04/08_deltanet/` | `reference_ch4.py` لایه و برآوردگر حافظهٔ مرجع را می‌آزماید؛ `hybrid_models.py` لایهٔ بازگشتی GatedDeltaNet را در Qwen3.5 پیاده می‌کند | کد مرجع برای `GatedDeltaNet.forward(x)` رابط تولید/کش GPT ندارد؛ مقایسهٔ کش با برچسب `unsupported` ثبت می‌شود |
| `ch04/09_dsa/gpt_with_kv_dsa.py` | `reference_ch4.py` (توجه تنک/DSA با حافظه) | در موتور استنتاج مدل وزن‌دار DSA ثبت نشده؛ آزمون مرجع اجرا می‌شود |
| `ch04/10_kv-sharing/gpt_with_kv_mha.py` و `gpt_with_kv_sharing.py` | `reference_ch4.py`؛ اشتراک KV در `hybrid_models.py` (Gemma4) | Gemma4-E4B محلی |

## منابع LLMs-from-scratch، فصل پنج

| نوت‌بوک/فایل | پیاده‌سازی و آزمون | وضعیت وزن |
| --- | --- | --- |
| `ch05/07_gpt_to_llama/converting-gpt-to-llama2.ipynb` | `reference_ch5.py` و `extra_models.py` (Llama 2) | `meta-llama/Llama-2-7b-hf` gated (403 با حساب فعلی) |
| `ch05/07_gpt_to_llama/converting-llama2-to-llama3.ipynb` و `standalone-llama32` | `reference_ch5.py` و `extra_models.py` (Llama 3/3.2) | `Meta-Llama-3-8B` و `Llama-3.2-1B` gated |
| `ch05/11_qwen3/standalone-qwen3*.ipynb` (dense و MoE، با و بدون کش) | `reference_ch5.py`، `models_scratch.py`، `extra_models.py` | 0.6B/1.7B محلی؛ 4B/4B-Base ناقص/غیرمحلی؛ `Qwen3-30B-A3B(-Base)` دریافت کامل نشده |
| `ch05/12_gemma3/standalone-gemma3*.ipynb` | `reference_ch5.py` و `models_scratch.py` | 270m و 1b-pt محلی |
| `ch05/13_olmo3/standalone-olmo3*.ipynb` | `reference_ch5.py` و `extra_models.py` | `allenai/Olmo-3-1025-7B` دانلود کامل نشد (شبکهٔ کند) |
| `ch05/15_tiny-aya/` | `reference_ch5.py` و `extra_models.py` | `CohereLabs/tiny-aya-base` و `global` gated |
| `ch05/16_qwen3.5/qwen3.5*.ipynb` | `reference_ch5.py` و `hybrid_models.py` | `Qwen/Qwen3.5-2B` محلی |
| `ch05/17_gemma4/standalone-gemma4*.ipynb` | `reference_ch5.py` و `hybrid_models.py` | `google/gemma-4-E4B-it` در `hub/gemma-4-E4B-it` محلی |
| `ch05/18_muon/` | `reference_ch4.py` آزمون گام بهینه‌ساز Muon/AdamW | بهینه‌ساز آموزشی است، نه مدل استنتاج |

## روش‌های ۲۵گانه و پروتکل

- ۲۵ کلید ثبت‌شده در `app/engine/kv_methods/` با کلیدهای موتور شبیه‌سازی `myTest` هم‌نام‌اند: چهار خط مبنا (`full_kv`, `random`, `first_k`, `last_k`) و بیست‌ویک سیاست دیگر از جمله `mmr_greedy`. توضیح و حدود تقریب هر کدام در [policies.md](policies.md) آمده است.
- `app/engine/methods.py` انتخاب‌های هر لایه را از توجه و Q/K واقعیِ prefill (که خود روی `KVCache` ازپیش‌تخصیص‌یافته اجرا می‌شود) می‌گیرد. ارزیابی هر ماسک با `cached_rows` و حذف فیزیکی توکن‌ها با جایگاه‌های اصلی RoPE انجام می‌شود.
- `capture_layers` و همهٔ مسیرهای داور/آسیب از `KVCache` مشترک استفاده می‌کنند. آزمون `_engine_parity` در `reference_ch4.py` فایل `gpt_with_kv_cache_optimized.py` را به‌عنوان محاسبه‌گر مستقل با وزن یکسان به کار می‌برد.
- خروجی شبیه‌سازی `myTest` و نتایج پروتکل پیشین `futurekl` با اندازه‌گیری‌های `final_res` ترکیب نمی‌شوند. تصمیم‌ها و محدودیت‌های علمی در [رسالهٔ بازنگری‌شده](../رساله_نهایی.md) و [راهنمای اجرا](usage.md) آمده است.

## سینک با بهترین‌روش‌های `myTest`

نسخهٔ مرجع `myTest` در `origin/main`، شناسهٔ `84ab5b5d93396c1cbb3b6c215a038ba3bc54546c` است. اصلاحات عملی این نسخه به `finalToday` منتقل شد:

| بهترین‌روش در `myTest` | جایگاه در `finalToday` | آزمون |
| --- | --- | --- |
| افق پیش‌فرض ۱۰۰ (`2f1fc28`) | `app/config.py`، `app/schemas.py`، `run_experiments.py`، `frontend/src/components/ConfigPanel.tsx`، `GuidePage.tsx` | `tests/test_api.py`، `tests/test_experiments.py` |
| مدیریت ستون‌های کش با حذف تکراری، مرتب‌سازی و اعتبارسنجی ماسک | `KVCache.keep_columns` در `app/engine/kv_cache.py` | `tests/test_stats.py::test_cache_keep_columns_deduplicates_sorts_and_checks_mask` |
| حفاظت از مقادیر غیرمتناهی در همبستگی رتبه‌ای | `rank_metrics` در `app/engine/methods.py` | `tests/test_stats.py::test_rank_metrics_handles_nonfinite_scores` و `tests/test_engine_unit.py` |
| حکم آماری: ویلکاکسون زوجی، تصحیح هولم، بوت‌استرپ، $R^2$ رتبه‌ای، اسپیرمن جزئی و گروه‌بندی بذردار | `app/stats.py` (پورت `statisticalVerdictEngine.ts`) | `tests/test_stats.py` |
| خلاصه‌آماری با بازهٔ اطمینان و مقایسهٔ زوجی در برابر `random` | `summarize_results.py` (ستون‌های CI و `*_vs_random_*` و `p_holm`) | `tests/test_experiments.py::test_real_engine_with_tiny_cpu_model` |
| اثر انگشت تنظیمات برای بازتولیدپذیری | `config_fingerprint` در `app/stats.py` و ردیف `fingerprint` در خلاصهٔ JSON | `tests/test_stats.py::test_config_fingerprint_is_stable_and_readable` |
| برش از چپ و کف `1e-30` در واگرایی | `run_measurement` (برش `ids[:, -max_tokens:]`) و `divergence_rows` (از قبل هم‌سان بودند) | `tests/test_engine_unit.py` و `tests/test_protocol_v2.py` |
| X5 پایداری ترتیب روش‌ها در بودجه‌های مختلف | `budget_order_stability` در `app/stats.py` و `budget_stability`/`--x5` در `summarize_results.py` | `tests/test_stats.py::test_spearman_and_x5_budget_stability` و `tests/test_experiments.py::test_x5_budget_stability_across_fractions` |
| کنترل خنثی میانگین embedding | `mean_embedding_control` و `neutral_embedding_audit` در `app/engine/controls.py` | `tests/test_controls.py` |
| مقایسهٔ زوجی مشترک سیاست با خط مبنای `random` (`84ab5b5`) | `compare_policy_vs_random` در `app/stats.py` و استفاده در `summarize_results.py` | `tests/test_stats.py::test_compare_policy_vs_random_contract` و `tests/test_experiments.py` |
| تثبیت قطعیت `base.py` و `rank_metrics` (الهام‌گرفته از `FINAL_TODAY_BASE_DETERMINISM` در `84ab5b5`) | `LayerContext.protected`، `EvictionMethod._topk_mask`، `EvictionMethod._project_heads` و `rank_metrics` | `tests/test_stats.py::test_base_determinism_contracts` |

بهترین‌روش‌های `myTest` که به‌دلیل تفاوت بنیادی موتور شبیه‌سازی TypeScript با استنتاج پایتونی قابل انتقال مستقیم نبودند، وارد نشدند: شبیه‌سازی روش‌های ۲۵گانه با بذر مصنوعی، قاعدهٔ حداقل افق ۴ برای `EOS` (پروتکل این پروژه `m_eff` را در نخستین `EOS` متوقف می‌کند) و بازآزمایی کش `use_cache` که جای خود را به آزمون‌های `capture_layers`/`KVCache` و `reference_ch4.py` داده است. داده‌های ساختگی و مقادیر نمونهٔ جایگزین نیز وارد این پروژه نشده‌اند.
