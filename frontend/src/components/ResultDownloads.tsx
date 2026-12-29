import { Download } from 'lucide-react';
import { useApp } from '../context/AppContext';
import { downloadText } from '../lib/format';
import { resultCsv } from '../lib/results';
import type { RunResult } from '../types';
import { Button } from './ui';

export function ResultDownloads({ id, result }: { id: string; result: RunResult }) {
  const { t, lang, pushToast } = useApp();
  const download = (kind: 'json' | 'tokens' | 'methods') => {
    const name = `futurekl_${id.replace(/[^\w.-]/g, '_')}`;
    try {
      if (kind === 'json') downloadText(`${name}.json`, JSON.stringify(result, null, 2));
      else downloadText(`${name}_${kind}.csv`, resultCsv(id, result, kind), 'text/csv');
    } catch (error) {
      pushToast('error', `${t('error_title')}: ${String(error)}`);
    }
  };
  return (
    <div className="flex flex-wrap gap-2" role="group" aria-label={`${lang === 'fa' ? 'دریافت نتیجه' : 'Download result'} ${id}`}>
      <Button size="sm" variant="outline" icon={<Download size={14} />} onClick={() => download('json')}>{t('export_json')}</Button>
      <Button size="sm" variant="outline" onClick={() => download('tokens')}>{lang === 'fa' ? 'توکن‌ها (CSV)' : 'Tokens CSV'}</Button>
      {!!result.methods?.length && <Button size="sm" variant="outline" onClick={() => download('methods')}>{lang === 'fa' ? 'همهٔ روش‌ها (CSV)' : 'All methods CSV'}</Button>}
    </div>
  );
}