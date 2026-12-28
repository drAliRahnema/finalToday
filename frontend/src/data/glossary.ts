export interface GlossaryEntry {
  id: string;
  term_fa: string;
  term_en: string;
  def_fa: string;
  def_en: string;
  tag: string;
  formula?: string;
}

export const GLOSSARY: GlossaryEntry[] = [
  {
    id: 'future_kl',
    term_fa: 'Future-KL (اهميت علّی توکن)',
    term_en: 'Future-KL (causal token utility)',
    tag: 'core',
    formula: 'imp(t_i) = Σ_{k=0}^{m_eff−1} KL( p(·|P, Y_{<k}) ‖ p(·|P∖{t_i}, Y_{<k}) )',
    def_fa: 'میزان تغییر توزیع پیش‌بینی مدل در گام‌های آیندهٔ ادامهٔ مرجع، وقتی یک توکن از پرسش به‌طور فیزیکی حذف شود. جمع KL روی افق m_eff توکن ادامهٔ مرجع است.',
    def_en: 'How much the model’s next-token distribution over the future reference continuation changes when one prompt token is physically deleted; summed KL over the m_eff horizon steps.',
  },
  {
    id: 'remove_gap',
    term_fa: 'حذف با پرش جایگاه (remove_gap)',
    term_en: 'Removal with original positions (remove_gap)',
    tag: 'protocol',
    def_fa: 'تنها مداخلهٔ این آزمایشگاه: توکن از دنباله حذف می‌شود، اما توکن‌های باقی‌مانده شناسه‌های جایگاه اصلی RoPE خود را نگه می‌دارند؛ بنابراین یک «حفره» در شمارهٔ جایگاه‌ها ایجاد می‌شود.',
    def_en: 'The only intervention used here: the token is deleted from the sequence while every remaining token keeps its original RoPE position id, leaving a gap in position numbering.',
  },
  {
    id: 'remove_compact',
    term_fa: 'حذف با جایگاه پیوسته (remove_compact)',
    term_en: 'Removal with compact positions (remove_compact)',
    tag: 'protocol',
    def_fa: 'گونهٔ کنترلی حذف که جایگاه‌ها را از صفر دوباره شماره‌گذاری می‌کند. در گزارش چهارمدلی نشان داده شد که رتبه‌بندی اهمیت به این سیاست جایگاه حساس است (ρ حدود ۰٫۶۴ تا ۰٫۸۴).',
    def_en: 'Control variant that re-indexes positions contiguously after deletion. The 4-model report shows the importance ranking is sensitive to this position policy (ρ ≈ 0.64–0.84).',
  },
  {
    id: 'm_eff',
    term_fa: 'افق مؤثر (m_eff)',
    term_en: 'Effective horizon (m_eff)',
    tag: 'protocol',
    def_fa: 'تعداد توکن‌های مؤثر ادامهٔ مرجع که تا رسیدن به EOS در جمع KL شمرده می‌شوند؛ ردیف‌های بعد از EOS صفر می‌مانند.',
    def_en: 'Number of reference-continuation tokens actually scored before EOS; rows after EOS are zeroed.',
  },
  {
    id: 'sink',
    term_fa: 'توکن‌های Sink',
    term_en: 'Attention sink tokens',
    tag: 'protocol',
    def_fa: 'چهار توکن نخست پرسش که در همهٔ سیاست‌ها و مجموعهٔ نگه‌داشتهٔ داور محافظت می‌شوند و در همبستگی‌های رتبه‌ای (اسپیرمن/کندال) کنار گذاشته می‌شوند.',
    def_en: 'The first four prompt tokens; protected in every keep set and excluded from rank correlations.',
  },
  {
    id: 'kl_div',
    term_fa: 'واگرایی کولبک–لیبلر (KL)',
    term_en: 'Kullback–Leibler divergence',
    tag: 'metric',
    formula: 'KL(p‖q) = Σ_v p(v) log( p(v) / q(v) )',
    def_fa: 'فاصلهٔ نامتقارن دو توزیع احتمال روی کل واژه‌نامه. جهت ثابت این پروژه KL(توزیع کامل ‖ توزیع پس از حذف) است.',
    def_en: 'Asymmetric distance between two full-vocabulary distributions. Direction is fixed as KL(full ‖ removed).',
  },
  {
    id: 'delta_nll',
    term_fa: 'آسیب حذف (ΔNLL)',
    term_en: 'Removal damage (ΔNLL)',
    tag: 'metric',
    def_fa: 'افزایش میانگین NLL هر گام ادامهٔ مرجع وقتی توکن‌های خارج از مجموعهٔ نگه‌داشتهٔ یک روش به‌طور فیزیکی حذف می‌شوند (پروتکل فقط‌حذف).',
    def_en: 'Mean per-step increase in reference-continuation NLL after physically deleting all tokens outside a method’s keep set.',
  },
  {
    id: 'spearman',
    term_fa: 'اسپیرمن ρ و کندال τ',
    term_en: 'Spearman ρ & Kendall τ',
    tag: 'metric',
    def_fa: 'همبستگی رتبه‌ای نمرهٔ توکنی یک روش با اهمیت داور. ρ=۱ هم‌رتبه‌بندی کامل، ρ=۰ بی‌ارتباط و ρ منفی نشانهٔ رتبه‌بندی وارونه است.',
    def_en: 'Rank correlation between a method’s token scores and oracle importance; ρ=1 identical ordering, 0 unrelated, negative inverted.',
  },
  {
    id: 'recall_jaccard',
    term_fa: 'Recall@K و جاکارد',
    term_en: 'Recall@K & Jaccard',
    tag: 'metric',
    def_fa: 'Recall@K سهم K توکن برتر مشترک روش و داور است؛ جاکارد شباهت مجموعهٔ نگه‌داشتهٔ روش با مجموعهٔ نگه‌داشتهٔ داور در همان سهمیه.',
    def_en: 'Recall@K is the overlap of top-K tokens; Jaccard is the overlap of the two keep sets at the same budget.',
  },
  {
    id: 'gqa',
    term_fa: 'GQA / MQA',
    term_en: 'Grouped / Multi-Query Attention',
    tag: 'architecture',
    def_fa: 'چند سر پرسش به سرهای KV کم‌تری متصل می‌شوند تا حافظهٔ KV کاهش یابد: Qwen3 با ۱۶ سر پرسش و ۸ سر KV (GQA) و Gemma3 با ۴ سر پرسش و ۱ سر KV (MQA).',
    def_en: 'Groups of query heads share KV heads to shrink the KV cache: Qwen3 uses 16 query / 8 KV heads, Gemma3 uses 4 query / 1 KV head.',
  },
  {
    id: 'rope',
    term_fa: 'RoPE (جایگاه‌گذاری چرخشی)',
    term_en: 'Rotary Position Embedding',
    tag: 'architecture',
    def_fa: 'شناسه‌های جایگاه با چرخش بردارهای Q/K اعمال می‌شوند؛ حذف توکن بدون شماره‌گذاری مجدد، پرش جایگاه ایجاد می‌کند که پیاده‌سازی از-صفر آن را صریح و درست اعمال می‌کند.',
    def_en: 'Position ids rotate Q/K vectors; deleting a token without re-indexing produces a position gap, handled explicitly by the from-scratch implementations.',
  },
  {
    id: 'swa',
    term_fa: 'توجه لغزان (SWA)',
    term_en: 'Sliding-window attention (SWA)',
    tag: 'architecture',
    def_fa: 'در Gemma3 لایه‌های لغزان فقط به ۵۱۲ توکن اخیر توجه می‌کنند (نسبت ۵ لغزان به ۱ کامل). این پنجره در سقف ۳۸۴ توکنی آزمایش‌های فعلی فعال نمی‌شود.',
    def_en: 'Gemma3 sliding layers attend only to the last 512 tokens (5 sliding : 1 full). At the 384-token cap of current tests the window does not bind.',
  },
  {
    id: 'kv_cache',
    term_fa: 'حافظهٔ KV و سیاست‌های حذف',
    term_en: 'KV cache & eviction policies',
    tag: 'method',
    def_fa: 'در تولید توکن‌به‌توکن، K و V هر توکن گذشته ذخیره می‌شوند. ۲۵ سیاست رسمی (H2O، SnapKV، Quest، PyramidKV، AdaKV، DuoAttention و…) تصمیم می‌گیرند کدام توکن‌ها در سهمیهٔ معین بمانند.',
    def_en: 'During autoregressive decoding, K/V of past tokens are cached. 25 official policies (H2O, SnapKV, Quest, PyramidKV, AdaKV, DuoAttention, …) decide which tokens stay within a budget.',
  },
];
